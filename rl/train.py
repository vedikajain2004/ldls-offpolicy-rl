#!/usr/bin/env python3
"""Training (GPU): one LoRA run on stored rollouts with DPO (B1), off-policy clipped PG (B2) or naive PG.

    # round 1 (from the base model)
    python -m rl.train --loss dpo   --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt \
                       --pairs data/r0/pairs_tok.jsonl --out runs/r1_dpo
    python -m rl.train --loss pg    --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_pg
    python -m rl.train --loss naive --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_naive
    # round 2 (continue from the round-1 policy that sampled round 1; stale round-0 data reweighted)
    python -m rl.train --loss pg --init-adapter runs/r1_pg/adapter --rollouts data/r1/rollouts.jsonl \
                       --stale data/r0/rollouts.jsonl --prepass data/r1/prepass_r1.pt --out runs/r2_pg
    python -m rl.train --loss dpo --init-adapter runs/r1_pg/adapter --dpo-ref init ...
    # bonus: KTO on unpaired verifier labels, same round-0 rollouts as DPO
    python -m rl.train --loss kto   --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_kto
    # smoke test before any GPU job (project rule): same script, tiny model, CPU, 2 steps
    RL_TINY=1 python -m rl.train --loss pg ... --dry-run

Logs one json line per optimiser step to <out>/log.jsonl (loss, DPO margin and accuracy, B2 clip
fraction, mean w, KL, ...) and saves the adapter to <out>/adapter.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.data import groups_with_signal, load_items, load_pairs, masks_file_of  # noqa: E402
from rl.logprobs import HeadFP32, backbone_and_head, completion_logprobs, length_buckets, load_mask_table, make_batch  # noqa: E402
from rl.losses import dpo_loss, group_advantages, kto_loss, kto_reference_point, pg_loss, seq_logprob  # noqa: E402
from rl import runctl  # noqa: E402

PAD = 128004


def pad_stack(seqs: list, device) -> torch.Tensor:
    T = max(len(s) for s in seqs)
    out = torch.zeros((len(seqs), T), dtype=torch.float32)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.as_tensor(s, dtype=torch.float32)
    return out.to(device)


def build_model(args, device, dtype):
    """pi_theta on the Bhaskera Stack (rl/policy.py): new LoRA, or continue an adapter (round >= 2)."""
    from rl.policy import build_policy
    model, info = build_policy(device, dtype, trainable=True, init_adapter=args.init_adapter, qlora=args.qlora,
                               r=args.lora_r, alpha=args.lora_alpha, targets=args.targets, backend=args.backend)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model, info


def _step_of(line: str):
    try:
        return json.loads(line)["step"]
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loss", required=True, choices=["dpo", "pg", "naive", "kto"])
    ap.add_argument("--rollouts", nargs="+", required=True, help="fresh rollout file(s)")
    ap.add_argument("--stale", nargs="*", default=[], help="older rollout file(s) mixed in (PG, round 2)")
    ap.add_argument("--prepass", nargs="+", required=True, help="prepass .pt file(s) covering all rollouts")
    ap.add_argument("--pairs", default=None, help="pairs_tok.jsonl (DPO)")
    ap.add_argument("--init-adapter", default=None, help="continue training this adapter (round 2)")
    ap.add_argument("--dpo-ref", default="base", choices=["base", "init"], help="DPO reference in round 2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eps", type=float, default=config.PG["eps"])
    ap.add_argument("--C", type=float, default=config.PG["C"])
    ap.add_argument("--beta", type=float, default=None, help="PG: KL coefficient; DPO: beta")
    ap.add_argument("--no-std-norm", action="store_true", help="Dr. GRPO: do not divide A by the group std")
    ap.add_argument("--groups-per-step", type=int, default=config.PG["groups_per_step"])
    ap.add_argument("--pairs-per-step", type=int, default=config.DPO["pairs_per_step"])
    ap.add_argument("--micro-tokens", type=int, default=12288, help="padded tokens per micro-batch")
    ap.add_argument("--micro-items", type=int, default=16)
    ap.add_argument("--trainer-mask", default="on", choices=["on", "off"],
                    help="apply the sampler's grammar mask when computing pi (A2); off = unmasked pi vs masked mu")
    ap.add_argument("--lora-r", type=int, default=config.LORA["r"])
    ap.add_argument("--lora-alpha", type=int, default=config.LORA["alpha"])
    ap.add_argument("--targets", nargs="+", default=config.LORA["targets"])
    ap.add_argument("--qlora", action=argparse.BooleanOptionalAction, default=config.QLORA,
                    help="NF4 base via Bhaskera (default on for RL_MODEL=3b); the prepass must match")
    ap.add_argument("--backend", default="auto", choices=["auto", "bhaskera", "hf"])
    ap.add_argument("--kto-data", default="all", choices=["all", "signal", "pairs"],
                    help="KTO: every labelled completion (default), only 0<k<G groups, or only DPO-pair completions")
    ap.add_argument("--kto-lambda-d", type=float, default=None, help="KTO desirable weight (default: balance classes)")
    ap.add_argument("--kto-lambda-u", type=float, default=None)
    ap.add_argument("--kto-per-step", type=int, default=16, help="KTO: completions per optimiser step")
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=config.QLORA,
                    help="gradient checkpointing (default on for the 3B QLoRA run: without it a 12k-token micro-batch "
                         "of the 3B model needs > 80 GB of activations)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="CPU smoke test: 2 optimiser steps, tiny batches")
    ap.add_argument("--ckpt-every", type=int, default=10, help="save a resumable checkpoint every N steps")
    ap.add_argument("--ckpt-minutes", type=float, default=4.0, help="... and at least every N minutes")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in --out and start over")
    args = ap.parse_args()

    is_pg = args.loss in ("pg", "naive")
    is_kto = args.loss == "kto"
    passes = args.passes or (config.PG["passes"] if is_pg else config.DPO["passes"])
    lr = args.lr or (config.PG["lr"] if is_pg else config.DPO["lr"])
    beta = args.beta if args.beta is not None else (config.PG["beta"] if is_pg else config.DPO["beta"])
    if args.dry_run:
        args.max_steps, args.groups_per_step, args.pairs_per_step = 2, 2, 2
        args.micro_tokens, args.micro_items = 4096, 4
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    ckpt = out / "ckpt"
    if (out / "DONE").exists() and not args.fresh:
        print(f"{out} is already finished (DONE); nothing to do")
        return
    resume = (ckpt / "state.pt").exists() and not args.fresh and not args.dry_run
    if resume:                                    # continue from the last checkpoint (job hit the time limit)
        args.init_adapter_orig = args.init_adapter
        args.init_adapter = str(ckpt / "adapter")
        print(f"resuming from {ckpt}", flush=True)
    clock = runctl.Clock()

    model, model_info = build_model(args, device, dtype)
    _, lm_head = backbone_and_head(model)
    head = HeadFP32(lm_head)
    n_vocab = lm_head.weight.shape[0]
    use_mask = args.trainer_mask == "on"

    pre = {}
    for p in args.prepass:
        if args.dry_run and not Path(p).exists():
            print(f"dry run: {p} does not exist yet; using mu as pi_old and pi_ref")
            continue
        pre.update(torch.load(p, weights_only=False)["lp"])
    files = list(args.rollouts) + list(args.stale)
    items, tables, offset = [], [], 0
    for f in files:
        its = load_items(f)
        mf = masks_file_of(f)
        tab = load_mask_table(mf, n_vocab, device) if (mf and mf.exists() and use_mask) else None
        for it in its:
            it["stale"] = f in args.stale
            if tab is not None and it["mask_ids"] is not None:      # one global table: shift this file's ids
                it["mask_ids"] = [m + offset if m >= 0 else -1 for m in it["mask_ids"]]
            elif not use_mask:
                it["mask_ids"] = None
        if tab is not None:
            tables.append(tab)
            offset += tab.shape[0]
        items += its
    masks = torch.cat(tables) if tables else None
    if args.dry_run:
        for it in items:
            if it["key"] not in pre:
                mu = torch.tensor(it["mu"])
                pre[it["key"]] = {"old": mu, "ref": mu, "old_un": mu, "ref_un": mu}
    missing = [it["key"] for it in items if it["key"] not in pre]
    if missing and not args.dry_run:
        sys.exit(f"{len(missing)} completions have no prepass log-probs (first: {missing[0]})")
    items = [it for it in items if it["key"] in pre]
    sfx = "" if use_mask else "_un"
    for it in items:
        lp = pre[it["key"]]
        it["old"], it["ref"] = lp["old" + sfx].tolist(), lp["ref" + sfx].tolist()
    by_key = {it["key"]: it for it in items}

    # ------------------------------------------------------------------ work units
    if is_pg:
        groups = groups_with_signal(items)
        if args.dry_run and not groups:          # smoke test only: tiny model may score all zeros
            for i, it in enumerate(items):
                it["reward"] = float(i % 2)
            groups = groups_with_signal(items)
            print("dry run: no reward variance, using synthetic alternating rewards")
        units = []
        for g, its in groups.items():
            r = torch.tensor([it["reward"] for it in its])
            A = group_advantages(r.unsqueeze(0), std_norm=not args.no_std_norm, eps=config.PG["adv_eps"])[0]
            for it, a in zip(its, A.tolist()):
                it["adv"] = a
            units.append(its)
        per_step = args.groups_per_step
        data_info = {"groups_with_signal": len(units), "completions_used": sum(len(u) for u in units),
                     "stale_completions_used": sum(it.get("stale", False) for u in units for it in u),
                     "groups_total": len({it["group"] for it in items}), "completions_total": len(items)}
    elif is_kto:
        if args.dpo_ref != "base":
            sys.exit("KTO is run against the base reference (the bonus compares it with DPO-r1 on round-0 data)")
        pool = items
        if args.kto_data == "signal":
            pool = [it for its in groups_with_signal(items).values() for it in its]
        elif args.kto_data == "pairs":
            keys = {it["key"] for c, r in load_pairs(args.pairs, by_key) for it in (c, r)}
            pool = [it for it in items if it["key"] in keys]
        if args.dry_run and len({it["reward"] > 0 for it in pool}) < 2:
            for i, it in enumerate(pool):
                it["reward"] = float(i % 2)
        n_d = sum(it["reward"] > 0 for it in pool)
        n_u = len(pool) - n_d
        lam_d, lam_u = 1.0, 1.0                       # paper: lam_d n_d / (lam_u n_u) in [1, 4/3]
        if n_d and n_u:
            if n_d < n_u:
                lam_d = min(10.0, n_u / n_d)
            else:
                lam_u = min(10.0, n_d / n_u)
        lam_d = args.kto_lambda_d or lam_d
        lam_u = args.kto_lambda_u or lam_u
        rng_k = random.Random(args.seed)
        rng_k.shuffle(pool)
        units = [[it] for it in pool]
        per_step = args.kto_per_step if not args.dry_run else 4
        ref_key = "old" if args.dpo_ref == "init" else "ref"
        data_info = {"kto_data": args.kto_data, "completions_used": len(pool), "desirable": n_d, "undesirable": n_u,
                     "lambda_d": lam_d, "lambda_u": lam_u, "completions_total": len(items)}
    else:
        if not args.pairs:
            sys.exit("--pairs is required for DPO")
        pairs = [p for p in load_pairs(args.pairs, by_key)] if not args.dry_run else \
            [p for p in _dry_pairs(items)]
        units = [[c, r] for c, r in pairs]
        per_step = args.pairs_per_step
        ref_key = "old" if args.dpo_ref == "init" else "ref"
        data_info = {"pairs": len(units), "completions_used": len({it["key"] for u in units for it in u}),
                     "dpo_reference": "init adapter (round-1 policy)" if args.dpo_ref == "init" else "base model"}
    steps_per_pass = math.ceil(len(units) / per_step)
    total_steps = steps_per_pass * passes if not args.max_steps else min(args.max_steps, steps_per_pass * passes)

    from rl.policy import build_optimizer
    opt, params = build_optimizer(model, model_info, lr)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    cfg = {**vars(args), "passes": passes, "lr": lr, "beta": beta, "device": device, "dtype": str(dtype),
           "resumed_from_checkpoint": resume,
           "total_steps": total_steps, **{k: v for k, v in model_info.items() if not k.startswith("_")}, **data_info}
    if not resume:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: cfg[k] for k in ("loss", "lr", "beta", "passes", "total_steps", "trainable_params",
                                           "lora_modules")} | data_info, indent=1), flush=True)

    start_step, prior_min = 0, 0.0
    if resume:
        st = torch.load(ckpt / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_step = st["step"]
        prior_min = st.get("minutes", 0.0)
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed at step {start_step}/{total_steps}", flush=True)
    if resume and (out / "log.jsonl").exists():
        # a hard kill (no warning) may have logged steps after the last checkpoint: they are redone, drop them
        keep = [ln for ln in (out / "log.jsonl").read_text().splitlines()
                if ln.strip() and _step_of(ln) is not None and _step_of(ln) < start_step]
        (out / "log.jsonl").write_text("".join(x + "\n" for x in keep))
    log = (out / "log.jsonl").open("a" if resume else "w")

    def save_ckpt(next_step: int) -> None:
        tmp = out / "ckpt.tmp"
        model.save_pretrained(tmp / "adapter")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": next_step,
                    "torch_rng": torch.get_rng_state(), "minutes": prior_min + (time.time() - t_start) / 60},
                   tmp / "state.pt")
        if ckpt.exists():
            import shutil
            shutil.rmtree(ckpt)
        tmp.rename(ckpt)

    model.train()
    step = 0
    for ep in range(passes):
        order = list(range(len(units)))
        random.Random(args.seed * 1000 + ep).shuffle(order)      # fixed per pass, so a resumed run replays it
        for s0 in range(0, len(order), per_step):
            if step >= total_steps:
                break
            if step < start_step:                               # already done before the restart
                step += 1
                continue
            ts = time.time()
            batch_units = [units[i] for i in order[s0:s0 + per_step]]
            flat = [it for u in batch_units for it in u]
            opt.zero_grad(set_to_none=True)
            agg: dict = {}
            if is_pg:
                n_tok = sum(len(it["token_ids"]) for it in flat)
                for idx in length_buckets(flat, args.micro_tokens, args.micro_items):
                    mb = [flat[i] for i in idx]
                    b = make_batch(mb, PAD, device)
                    logp = completion_logprobs(model, b, head=head, masks=masks)
                    loss, m = pg_loss(logp, pad_stack([it["old"] for it in mb], device),
                                      pad_stack([it["mu"] for it in mb], device),
                                      pad_stack([it["ref"] for it in mb], device),
                                      torch.tensor([it["adv"] for it in mb], device=device), b["mask"],
                                      eps=args.eps, C=args.C, beta=beta, naive=args.loss == "naive", n_tokens=n_tok)
                    loss.backward()
                    _accumulate(agg, m, weight=m["tokens"])
                agg["stale_frac"] = sum(it.get("stale", False) for it in flat) / len(flat)
                agg["mean_reward"] = sum(it["reward"] for it in flat) / len(flat)
            elif is_kto:
                # reference point z0 from mismatched pairs (x_i, y_{i+1}) of this step, no gradient
                mis = [{"prompt_ids": flat[i]["prompt_ids"], "token_ids": flat[(i + 1) % len(flat)]["token_ids"],
                        "mask_ids": flat[(i + 1) % len(flat)]["mask_ids"]} for i in range(len(flat))]
                kp, kr = [], []
                with torch.no_grad():
                    for idx in length_buckets(mis, args.micro_tokens, args.micro_items):
                        b = make_batch([mis[i] for i in idx], PAD, device)
                        kp.append(seq_logprob(completion_logprobs(model, b, head=head, masks=masks), b["mask"]))
                        with model.disable_adapter() if args.dpo_ref == "base" else _nullctx():
                            kr.append(seq_logprob(completion_logprobs(model, b, head=head, masks=masks), b["mask"]))
                z0 = kto_reference_point(torch.cat(kp), torch.cat(kr))
                for idx in length_buckets(flat, args.micro_tokens, args.micro_items):
                    mb = [flat[i] for i in idx]
                    b = make_batch(mb, PAD, device)
                    sl = seq_logprob(completion_logprobs(model, b, head=head, masks=masks), b["mask"])
                    ref = torch.tensor([sum(it[ref_key]) for it in mb], device=device)
                    des = torch.tensor([it["reward"] > 0 for it in mb], device=device)
                    loss, m = kto_loss(sl, ref, des, z0, beta=beta, lam_d=lam_d, lam_u=lam_u)
                    (loss * len(mb) / len(flat)).backward()
                    _accumulate(agg, {k: v for k, v in m.items() if v == v}, weight=len(mb))
            else:
                n_pairs = len(batch_units)
                for idx in length_buckets([u[0] for u in batch_units], args.micro_tokens // 2,
                                          max(1, args.micro_items // 2)):
                    mb = [batch_units[i] for i in idx]
                    its = [u[0] for u in mb] + [u[1] for u in mb]
                    b = make_batch(its, PAD, device)
                    logp = completion_logprobs(model, b, head=head, masks=masks)
                    sl = seq_logprob(logp, b["mask"])
                    ref = torch.tensor([sum(it[ref_key]) for it in its], device=device)
                    k = len(mb)
                    loss, m = dpo_loss(sl[:k], sl[k:], ref[:k], ref[k:], beta=beta)
                    (loss * k / n_pairs).backward()
                    _accumulate(agg, m, weight=k)
            if step == 0 and not is_pg and not is_kto:
                agg["start_loss_minus_log2"] = agg["loss"] - math.log(2)   # 0 when the policy starts at the reference
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            rec = {"step": step, "pass": ep, "lr": sched.get_last_lr()[0], "grad_norm": gn,
                   "sec": time.time() - ts, **{k: v for k, v in agg.items() if not k.startswith("_")}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 5 == 0 or step == total_steps - 1:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            step += 1
            clock.tick()
            if step < total_steps and not args.dry_run:
                if clock.should_stop():
                    save_ckpt(step)
                    log.close()
                    runctl.exit_incomplete(f"after step {step}/{total_steps}: {clock.reason()}")
                if (args.ckpt_every and step % args.ckpt_every == 0) or clock.every(args.ckpt_minutes, "ckpt"):
                    save_ckpt(step)        # survives a hard kill (node failure, shorter limit): loses <= a few minutes
    log.close()
    model.save_pretrained(out / "adapter")
    summary = {"minutes": prior_min + (time.time() - t_start) / 60, "steps": step, "resumed": resume, **data_info}
    if torch.cuda.is_available():            # this job segment's peak (Q4: what the LoRA targets cost)
        summary["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if ckpt.exists():                                # keep only what the next stage needs (course rule)
        import shutil
        shutil.rmtree(ckpt)
    if not args.dry_run:
        (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print(json.dumps(summary, indent=1))




class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _accumulate(agg: dict, m: dict, weight: float) -> None:
    w0 = agg.get("_w", 0.0)
    for k, v in m.items():
        if k == "tokens":
            continue
        agg[k] = (agg.get(k, 0.0) * w0 + v * weight) / (w0 + weight)
    agg["_w"] = w0 + weight


def _dry_pairs(items: list) -> list:
    """Dry run without a pairs file: pair the first two completions of a few prompts."""
    by_g: dict = {}
    for it in items:
        by_g.setdefault(it["group"], []).append(it)
    return [(its[0], its[1]) for its in by_g.values() if len(its) >= 2][:8]


if __name__ == "__main__":
    main()
