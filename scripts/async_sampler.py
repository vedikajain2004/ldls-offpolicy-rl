#!/usr/bin/env python3
"""Bonus: asynchronous loop, sampler side (CPU).  Samples the train split in small chunks until STOP (or for
--hours), always with the newest policy version it has: before each chunk it reads policies/LATEST, converts
that adapter to GGUF if needed, and tags the chunk with the version (sampler.policy_version).

On Param Rudra this is a CPU job chain next to the GPU trainer's chain; both see the same folder on /scratch:
    python slurm/submit.py --cpu async-sampler -- python scripts/async_sampler.py --worker 0 --of 1
    python slurm/submit.py async-trainer      -- python -m rl.async_train --root data/async --target-versions 12
At the time limit it finishes nothing half-way: the chunk in progress is resumed by the next job (same tasks,
seed and policy version, so the chunk is exactly what an uninterrupted run would have made).
On laptops (the original setup) scripts/async_sync.sh ships chunks to the cluster and fetches adapters.

Stop it with Ctrl-C or by creating <root>/STOP.  Everything else (settings, grammar, engine flags) is the
same as scripts/sample.py, so every chunk is a valid off-policy batch for rl/async_train.py.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil, runctl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(config.DATA_DIR / "async"))
    ap.add_argument("--worker", "--laptop", dest="laptop", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--chunk-tasks", type=int, default=8)
    ap.add_argument("--hours", type=float, default=0, help="0 = until STOP")
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=config.SAMPLER["max_new_tokens"])
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--seed-offset", type=int, default=config.REPLICATE,
                    help="replicate k (default: config.REPLICATE): shifts the task order and every chunk's sampler seed")
    args = ap.parse_args()
    root = Path(args.root)
    (root / "rollouts").mkdir(parents=True, exist_ok=True)
    (root / "policies").mkdir(parents=True, exist_ok=True)
    tasks = [t for t in envutil.load_tasks("train")][args.laptop::args.of]
    # continue after the chunks earlier jobs finished (a chunk is finished once its .sampler.json exists)
    n = len(list((root / "rollouts").glob(f"chunk_L{args.laptop}_*.sampler.json")))
    rng = random.Random(1000 * args.laptop + n + 7919 * args.seed_offset)
    t0, made = time.time(), 0
    order = []
    clock = runctl.Clock(min_margin=60)
    while True:
        if (root / "STOP").exists() or (args.hours and (time.time() - t0) / 3600 > args.hours) or \
                (args.max_chunks and made >= args.max_chunks):
            break
        if clock.should_stop():
            runctl.exit_incomplete(f"{n} chunks done: {clock.reason()}")
        plan_f = root / "rollouts" / "tmp" / f"chunk_L{args.laptop}_{n:05d}.plan.json"
        plan = json.loads(plan_f.read_text()) if plan_f.exists() else None   # a chunk a stopped job left half-done
        lp = root / "policies" / "LATEST"
        k = plan["k"] if plan else (int(lp.read_text().strip()) if lp.exists() else 0)
        lora = None
        if k > 0:
            ad = root / "policies" / f"v{k}" / "adapter"
            gg = root / "policies" / f"v{k}" / "adapter.gguf"
            if not gg.exists():
                subprocess.run([sys.executable, str(config.ROOT / "scripts" / "export_adapter.py"), "--adapter", str(ad),
                                "--out", str(gg)], check=True, capture_output=True)
            lora = gg
        if plan:
            chunk = plan["tasks"]
        else:
            if len(order) < args.chunk_tasks:
                nxt = tasks[:]
                rng.shuffle(nxt)
                order += nxt
            chunk, order = order[: args.chunk_tasks], order[args.chunk_tasks:]
            plan_f.parent.mkdir(parents=True, exist_ok=True)
            plan_f.write_text(json.dumps({"k": k, "tasks": chunk}))
        tf = root / "rollouts" / "tmp" / f"chunk_L{args.laptop}_{n:05d}.tasks.jsonl"
        envutil.write_jsonl(tf, chunk)
        out = root / "rollouts" / f"chunk_L{args.laptop}_{n:05d}.jsonl"
        tmp = root / "rollouts" / "tmp" / out.name
        cmd = [sys.executable, str(config.ROOT / "scripts" / "sample.py"), "--task-file", str(tf), "--round", str(k),
               "--seed", str(100000 * (args.laptop + 1) + n + 10_000_000 * args.seed_offset), "--max-new", str(args.max_new),
               "--out", str(tmp)]
        cmd += [] if args.no_grammar else ["--grammar"]
        cmd += ["--lora", str(lora)] if lora else []
        rc = runctl.run_children([cmd], logs=[tmp.with_suffix(".log")])[0]
        if rc == runctl.INCOMPLETE:
            runctl.exit_incomplete(f"chunk {n} half-done; the next job resumes it")
        if rc != 0:
            sys.exit(f"sampling chunk {n} failed (rc={rc}); see {tmp.with_suffix('.log')}")
        clock.tick()
        # tag with the policy version, then move into place (the .sampler.json last: the trainer waits for it)
        meta = json.loads(tmp.with_suffix(".sampler.json").read_text())
        meta.update({"policy_version": k, "created": time.time(), "n_tasks": len(chunk), "laptop": args.laptop})
        for suf in (".prompts.json", ".masks.json", ".run.json", ".sampler.log"):
            if tmp.with_suffix(suf).exists():
                tmp.with_suffix(suf).replace(out.with_suffix(suf))
        rows = envutil.read_jsonl(tmp)
        for r in rows:
            r["sampler"] = {**r["sampler"], "policy_version": k}
        envutil.write_jsonl(out, rows)
        out.with_suffix(".sampler.json").write_text(json.dumps(meta, indent=1))
        mean_r = sum(sum(r["rewards"]) for r in rows) / sum(len(r["rewards"]) for r in rows)
        print(f"chunk {n} ({len(chunk)} tasks) with policy v{k}: mean reward {mean_r:.3f}", flush=True)
        for f in (plan_f, tf, tmp, tmp.with_suffix(".log"), tmp.with_suffix(".resume.json"), tmp.with_suffix(".sampler.json")):
            if f.exists():
                f.unlink()
        n += 1
        made += 1


if __name__ == "__main__":
    main()
