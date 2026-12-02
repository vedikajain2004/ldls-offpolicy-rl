#!/usr/bin/env python3
"""Sample with N sampler processes side by side inside one CPU job, then merge.

A Param Rudra CPU node has far more cores than one llama.cpp decode stream uses well, and the class account
may only run a few jobs at once, so one job runs N shards (each with cores/N threads):

    python scripts/sample_shards.py --parallel 4 --split train --round 0 --grammar --out data/r0/rollouts.jsonl

All other arguments go to scripts/sample.py unchanged.  Shards go to <out>.shard<i>of<N>.jsonl and are merged
into <out> by scripts/merge_rollouts.py (the shard files are then deleted).  Every shard resumes on its own, so a job that hits its time limit
exits 99 and the resubmitted job continues each shard where it stopped (identical results, see sample.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl import runctl  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parallel", type=int, required=True)
    ap.add_argument("--threads-total", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    ap.add_argument("--out", required=True)
    args, rest = ap.parse_known_args()
    if any(a.startswith("--shard") or a.startswith("--threads") for a in rest):
        sys.exit("--shard/--threads are set by sample_shards.py")
    out, n = Path(args.out), args.parallel
    out.parent.mkdir(parents=True, exist_ok=True)
    runf = out.with_suffix(".run.json")
    if out.exists() and runf.exists() and json.loads(runf.read_text()).get("args") == rest \
            and json.loads(runf.read_text()).get("parallel") == n:
        print(f"{out} is already complete (same command); nothing to do")
        return
    threads = max(1, args.threads_total // n)
    shards = [out.with_name(f"{out.stem}.shard{i}of{n}.jsonl") for i in range(n)]
    cmds = [[sys.executable, HERE / "sample.py", *rest, "--shard", f"{i}/{n}", "--threads", threads, "--out", s]
            for i, s in enumerate(shards)]
    print(f"{n} sampler processes x {threads} threads -> {out}", flush=True)
    codes = runctl.run_children(cmds, logs=[s.with_suffix(".log") for s in shards])
    rc = runctl.combined_exit(codes)
    if rc == runctl.INCOMPLETE:
        runctl.exit_incomplete(f"shards {[i for i, c in enumerate(codes) if c == runctl.INCOMPLETE]} not finished")
    if rc != 0:
        for i, c in enumerate(codes):
            if c != 0:
                print(f"--- shard {i} failed (rc={c}); end of {shards[i].with_suffix('.log')}:\n"
                      + shards[i].with_suffix(".log").read_text()[-2000:], file=sys.stderr)
        sys.exit(rc)
    subprocess.run([sys.executable, HERE / "merge_rollouts.py", *map(str, shards), "--out", str(out)], check=True)
    runs = [json.loads(s.with_suffix(".run.json").read_text()) for s in shards]
    agg = {
        "out": str(out), "parallel": n, "threads_per_process": threads, "args": rest,
        "tasks": sum(r["tasks"] for r in runs), "completions": sum(r["completions"] for r in runs),
        "mean_reward": sum(r["mean_reward"] * r["completions"] for r in runs) / max(1, sum(r["completions"] for r in runs)),
        "format_ok": sum(r["format_ok"] * r["completions"] for r in runs) / max(1, sum(r["completions"] for r in runs)),
        # processes run side by side: the job's rate is the sum of the processes' rates
        "rollouts_per_hour": sum(r["rollouts_per_hour"] or 0 for r in runs),
        "peak_rss_gb_per_process": max(r["peak_rss_gb"] for r in runs),
        "interrupted_segments": sum(r.get("interrupted_segments", 0) for r in runs),
        "shards": runs,
    }
    runf.write_text(json.dumps(agg, indent=2))
    for sh in shards:          # the merged file has everything: drop the shard copies (minimal data), keep logs
        for suf in (".jsonl", ".masks.json", ".prompts.json", ".sampler.json", ".run.json", ".resume.json"):
            sh.with_suffix(suf).unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in agg.items() if k != "shards"}, indent=1))


if __name__ == "__main__":
    main()
