#!/usr/bin/env python3
"""Bonus: asynchronous loop, trainer side (GPU).  Laptops keep sampling with the latest adapter
(scripts/async_sampler.py) while this job trains; every iteration publishes a new policy version.

Layout under --root (default data/async):
    rollouts/chunk_*.jsonl            chunks of G-completion groups; sampler.policy_version = version that sampled it
    policies/v{K}/adapter             PEFT adapter of version K (v0 = base model, no adapter)
    policies/v{K}/meta.json           parent, creation time, the iteration's statistics
    policies/LATEST                   newest K (written atomically)
    log.jsonl                         one line per iteration: lag histogram, ESS by lag, B2 metrics

One iteration, at policy version K:
    1. take the newest chunks (at most --window-tasks tasks, lag K - v <= --max-lag)
    2. teacher-forced, no gradient: pi_old = version K, pi_ref = base (adapter disabled) -- the GPU never samples
    3. per completion: lag = K - v_sampled, sequence log W = sum_t log(pi_old / mu); per token w = min(pi_old/mu, C)
       -> ESS/N by lag (sequence-level) vs the per-token truncated weights
    4. --steps B2 optimiser steps on the groups with reward variance; save version K+1
Iterations repeat until the job's time limit approaches (RL_DEADLINE / SLURM's warning signal; locally:
--time-budget-min), picking up chunks that arrived while the previous iteration trained.  Then it exits 99 and
slurm/job.sbatch resubmits it; the next job continues from policies/LATEST.  It finishes (exit 0) at
--target-versions or when <root>/STOP exists.

    python -m rl.async_train --root data/async --time-budget-min 32
    RL_TINY=1 python -m rl.async_train --root data/tiny/async --dry-run
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.data import groups_with_signal, load_items, masks_file_of  # noqa: E402
from rl.logprobs import HeadFP32, backbone_and_head, completion_logprobs, length_buckets, load_mask_table, make_batch  # noqa: E402
from rl.losses import group_advantages, pg_loss  # noqa: E402
from rl.policy import build_optimizer, build_policy  # noqa: E402
from rl import runctl  # noqa: E402

PAD = 128004


def latest(root: Path) -> int:
    p = root / "policies" / "LATEST"
    return int(p.read_text().strip()) if p.exists() else 0


def publish(root: Path, k: int) -> None:
    tmp = root / "policies" / "LATEST.tmp"
    tmp.write_text(f"{k}\n")
    tmp.replace(root / "policies" / "LATEST")


def ess_frac(logw: list) -> float:
    if not logw:
        return float("nan")
    m = max(logw)
    w = [math.exp(x - m) for x in logw]
    return (sum(w) ** 2) / sum(x * x for x in w) / len(w)


def gather(root: Path, k: int, max_lag: int, window_tasks: int) -> list:
    """Newest chunks first, until window_tasks tasks; skip chunks older than max_lag versions."""
    chunks = []
    for f in (root / "rollouts").glob("chunk_*.jsonl"):
        side = f.with_suffix(".sampler.json")
        if not side.exists():               # still being written / synced
            continue
        meta = json.loads(side.read_text())
        v = int(meta.get("policy_version", 0))
        if k - v > max_lag or v > k:
            continue
        chunks.append((f.stat().st_mtime, f, v, meta))
    chunks.sort(key=lambda c: c[0], reverse=True)
    out, n_tasks = [], 0
    for _, f, v, meta in chunks:
        if n_tasks >= window_tasks:
            break
        out.append((f, v, meta))
        n_tasks += int(meta.get("n_tasks", 0)) or sum(1 for _ in open(f))
    return out


def prune_versions(root: Path, k: int, keep: int) -> None:
    """Old versions: drop their weights (the sampler only ever needs the newest), keep meta.json for the plots."""
    for v in range(1, k + 1):
        vd = root / "policies" / f"v{v}"
        if v != k:
            (vd / "optimizer.pt").unlink(missing_ok=True)
        if v <= k - keep:
            for f in list((vd / "adapter").glob("*")) + [vd / "adapter.gguf"]:
                if f.exists():
                    f.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(config.DATA_DIR / "async"))
    ap.add_argument("--time-budget-min", type=float, default=32.0)
    ap.add_argument("--max-iterations", type=int, default=1000)
    ap.add_argument("--keep-versions", type=int, default=3,
                    help="keep the adapter weights of the newest N versions only (meta.json of all): minimal data")
    ap.add_argument("--target-versions", type=int, default=12,
                    help="finish (exit 0) once this version exists; until then a job that hits its time limit "
                         "exits 99 and slurm/job.sbatch resubmits it.  A file <root>/STOP also finishes it.")
    ap.add_argument("--steps", default="16",
                    help="B2 optimiser steps per new version: a number, or 'auto' = passes x (new groups with signal) / "
                         "groups-per-step, so every group gets the synchronous rounds' budget over its time in the "
                         "window, however slowly the samplers deliver (a fixed 16 overfits a slow sampler's few groups)")
    ap.add_argument("--passes", type=float, default=config.PG["passes"], help="with --steps auto")
    ap.add_argument("--groups-per-step", type=int, default=config.PG["groups_per_step"])
    ap.add_argument("--window-tasks", type=int, default=64)
    ap.add_argument("--max-lag", type=int, default=6)
    ap.add_argument("--min-new-tasks", type=int, default=8, help="wait for this many unseen tasks before an iteration")
    ap.add_argument("--lr", type=float, default=config.PG["lr"])
    ap.add_argument("--eps", type=float, default=config.PG["eps"])
    ap.add_argument("--C", type=float, default=config.PG["C"])
    ap.add_argument("--beta", type=float, default=config.PG["beta"])
    ap.add_argument("--qlora", action=argparse.BooleanOptionalAction, default=config.QLORA)
    ap.add_argument("--backend", default="auto", choices=["auto", "bhaskera", "hf"])
    ap.add_argument("--micro-tokens", type=int, default=12288)
    ap.add_argument("--micro-items", type=int, default=16)
    ap.add_argument("--export-gguf", action="store_true",
                    help="also write policies/v{K}/adapter.gguf before publishing K: the laptop sampler (Rudra is GPU-only, "
                         "so the sampler is on the laptop) then needs no converter of its own")
    ap.add_argument("--dry-run", action="store_true", help="CPU smoke test: one iteration, 2 steps, nothing published")
    args = ap.parse_args()
    if args.dry_run:
        args.max_iterations, args.steps, args.groups_per_step, args.min_new_tasks = 1, "2", 2, 0
        args.micro_tokens, args.micro_items = 4096, 4

    root = Path(args.root)
    (root / "policies").mkdir(parents=True, exist_ok=True)
    (root / "rollouts").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.time()
    k = latest(root)
    init = root / "policies" / f"v{k}" / "adapter"
    model, info = build_policy(device, dtype, trainable=True, init_adapter=str(init) if (k > 0 and init.exists()) else None,
                               qlora=args.qlora, backend=args.backend)
    opt, params = build_optimizer(model, info, args.lr)
    _, lm_head = backbone_and_head(model)
    head = HeadFP32(lm_head)
    n_vocab = lm_head.weight.shape[0]
    seen = set()
    # a later job of the chain continues exactly: optimizer moments and the chunks already used come back too
    state_f = root / "trainer_state.json"
    if k > 0 and state_f.exists() and not args.dry_run:
        st = json.loads(state_f.read_text())
        if st.get("version") == k:
            seen = set(st["seen"])
            of = root / "policies" / f"v{k}" / "optimizer.pt"
            if of.exists():
                opt.load_state_dict(torch.load(of, map_location=device))
            print(f"resumed trainer state at v{k}: {len(seen)} chunks already used", flush=True)
    log = (root / "log.jsonl").open("a") if not args.dry_run else open("/dev/null", "w")
    print(f"async trainer: start at version {k}, backend {info['backend']}, device {device}", flush=True)

    clock = runctl.Clock()
    finished = False
    for it in range(args.max_iterations):
        if (k >= args.target_versions or (root / "STOP").exists()) and not args.dry_run:
            finished = True                  # (a smoke test trains its 2 steps even on a finished run's chunks)
            (root / "STOP").touch()          # the sampler chain sees it and ends too (no one has to be awake)
            break
        if not args.dry_run and clock.should_stop():
            runctl.exit_incomplete(f"at version {k}: {clock.reason()}")
        if not clock.deadline and (time.time() - t0) / 60 > args.time_budget_min:
            break
        chunks = gather(root, k, args.max_lag, args.window_tasks)
        new = [c for c in chunks if str(c[0]) not in seen]
        n_new = sum(int(c[2].get("n_tasks", 0)) for c in new)
        if not chunks or n_new < args.min_new_tasks:
            if args.dry_run and not chunks:
                print("dry run: no chunks yet; nothing to train on")
                break
            time.sleep(20)
            continue
        ti = time.time()
        items, tables, offset = [], [], 0
        new_files = {str(c[0]) for c in new}
        for f, v, meta in chunks:
            its = load_items(f)
            for x in its:
                x["is_new"] = str(f) in new_files
            mf = masks_file_of(f)
            tab = load_mask_table(mf, n_vocab, device) if (mf and mf.exists()) else None
            for x in its:
                x["version"] = v
                x["lag"] = k - v
                x["sampled_at"] = meta.get("created", 0)
                if tab is not None and x["mask_ids"] is not None:
                    x["mask_ids"] = [m + offset if m >= 0 else -1 for m in x["mask_ids"]]
            if tab is not None:
                tables.append(tab)
                offset += tab.shape[0]
            items += its
        masks = torch.cat(tables) if tables else None

        # 2. teacher-forced pi_old (current version) and pi_ref (base), no gradient
        model.eval()
        with torch.no_grad():
            for idx in length_buckets(items, args.micro_tokens, args.micro_items):
                mb = [items[i] for i in idx]
                b = make_batch(mb, PAD, device)
                old = completion_logprobs(model, b, head=head, masks=masks)
                with model.disable_adapter():
                    ref = completion_logprobs(model, b, head=head, masks=masks)
                for j, x in enumerate(mb):
                    n = len(x["token_ids"])
                    x["old"], x["ref"] = old[j, :n].float().tolist(), ref[j, :n].float().tolist()
        # 3. lag and ESS by lag
        by_lag: dict = {}
        for x in items:
            d = by_lag.setdefault(x["lag"], {"logW": [], "w": [], "trunc": 0, "tok": 0, "age_min": []})
            lr_tok = [o - m for o, m in zip(x["old"], x["mu"])]
            d["logW"].append(sum(lr_tok))
            d["w"] += [min(math.exp(t), args.C) for t in lr_tok]
            d["trunc"] += sum(math.exp(t) > args.C for t in lr_tok)
            d["tok"] += len(lr_tok)
            if x["sampled_at"]:
                d["age_min"].append((time.time() - x["sampled_at"]) / 60)
        lag_stats = {str(L): {"completions": len(d["logW"]), "ess_frac_sequence": ess_frac(d["logW"]),
                              "per_token_mean_w": sum(d["w"]) / max(1, len(d["w"])),
                              "per_token_trunc_frac": d["trunc"] / max(1, d["tok"]),
                              "mean_age_min": sum(d["age_min"]) / len(d["age_min"]) if d["age_min"] else None}
                     for L, d in sorted(by_lag.items())}

        # 4. B2 on groups with reward variance
        groups = groups_with_signal(items)
        if args.dry_run and not groups:
            for i, x in enumerate(items):
                x["reward"] = float(i % 2)
            groups = groups_with_signal(items)
        units = []
        for its in groups.values():
            A = group_advantages(torch.tensor([x["reward"] for x in its]).unsqueeze(0), eps=config.PG["adv_eps"])[0]
            for x, a in zip(its, A.tolist()):
                x["adv"] = a
            units.append(its)
        if not units and not args.dry_run:          # no reward variance yet: do not publish an unchanged version
            seen |= {str(c[0]) for c in chunks}
            print(f"v{k}: {len(items)} completions but no group with reward variance; waiting for more", flush=True)
            time.sleep(20)
            continue
        model.train()
        agg: dict = {}
        rng = random.Random(1000 + k)
        new_units = sum(u[0].get("is_new", False) for u in units)
        if str(args.steps) == "auto":
            n_steps = max(1, math.ceil(args.passes * new_units / args.groups_per_step)) if new_units else 0
        else:
            n_steps = int(args.steps)
        if n_steps == 0 and not args.dry_run:     # the new chunks brought no group with signal: nothing to learn yet
            seen |= {str(c[0]) for c in chunks}
            print(f"v{k}: new chunks without reward variance; waiting for more", flush=True)
            time.sleep(20)
            continue
        for s in range(n_steps if units else 0):
            batch_units = rng.sample(units, min(args.groups_per_step, len(units)))
            flat = [x for u in batch_units for x in u]
            n_tok = sum(len(x["token_ids"]) for x in flat)
            opt.zero_grad(set_to_none=True)
            for idx in length_buckets(flat, args.micro_tokens, args.micro_items):
                mb = [flat[i] for i in idx]
                b = make_batch(mb, PAD, device)
                logp = completion_logprobs(model, b, head=head, masks=masks)
                pad = lambda key: torch.nn.utils.rnn.pad_sequence(  # noqa: E731
                    [torch.tensor(x[key], dtype=torch.float32) for x in mb], batch_first=True).to(device)
                loss, m = pg_loss(logp, pad("old"), pad("mu"), pad("ref"), torch.tensor([x["adv"] for x in mb], device=device),
                                  b["mask"], eps=args.eps, C=args.C, beta=args.beta, n_tokens=n_tok)
                loss.backward()
                for key, val in m.items():
                    agg.setdefault(key, []).append(val)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            clock.tick()
            if not args.dry_run and clock.should_stop():      # publish what this iteration has, then stop
                print(f"time limit: publishing after {s + 1}/{n_steps} steps", flush=True)
                break
        k_new = k + 1
        vdir = root / "policies" / f"v{k_new}"
        rec = {"iteration": it, "version_in": k, "version_out": k_new, "time": datetime.datetime.now().isoformat(timespec="seconds"),
               "created": time.time(), "chunks": len(chunks), "new_chunks": len(new), "completions": len(items),
               "groups_with_signal": len(units), "new_groups_with_signal": new_units,
               "steps": n_steps if units else 0, "iteration_sec": time.time() - ti,
               "lag": lag_stats, "mean_lag": sum(x["lag"] for x in items) / len(items),
               "train": {key: sum(v) / len(v) for key, v in agg.items() if key != "tokens"}}
        if args.dry_run:      # smoke test (tiny model): never publish into the real policy folder
            print("dry run: would publish", vdir, json.dumps({kk: rec[kk] for kk in ("completions", "mean_lag", "steps")}))
            break
        model.save_pretrained(vdir / "adapter")
        torch.save(opt.state_dict(), vdir / "optimizer.pt")
        (vdir / "meta.json").write_text(json.dumps(rec, indent=1))
        if args.export_gguf:
            import subprocess
            subprocess.run([sys.executable, str(config.ROOT / "scripts" / "export_adapter.py"), "--adapter",
                            str(vdir / "adapter"), "--out", str(vdir / "adapter.gguf")], check=True, capture_output=True)
        publish(root, k_new)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        seen |= {str(c[0]) for c in chunks}
        tmp_state = root / "trainer_state.json.tmp"
        tmp_state.write_text(json.dumps({"version": k_new, "seen": sorted(seen)}))
        tmp_state.replace(state_f)
        prune_versions(root, k_new, args.keep_versions)
        print(f"v{k}->v{k_new}: {len(items)} completions from {len(chunks)} chunks, mean lag {rec['mean_lag']:.2f}, "
              f"ESS/N by lag " + ", ".join(f"{L}:{s['ess_frac_sequence']:.2f}" for L, s in lag_stats.items()), flush=True)
        k = k_new
    log.close()
    print(json.dumps({"final_version": k, "minutes": (time.time() - t0) / 60}))
    if not finished and not args.dry_run and clock.deadline and clock.should_stop():
        runctl.exit_incomplete(f"at version {k}")


if __name__ == "__main__":
    main()
