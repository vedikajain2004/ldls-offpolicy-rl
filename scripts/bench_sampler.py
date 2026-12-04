#!/usr/bin/env python3
"""Part A measurements: naive baseline vs A1 vs A1 + A2 (and the KV-layout variants), same tasks, same seed.

    python scripts/bench_sampler.py --limit 10            # ~10 train tasks x G=8 per configuration
    python scripts/bench_sampler.py --limit 10 --reps 3   # repeat (project hygiene: mean and spread)
Resumable: finished (config, rep) runs are skipped, an interrupted one continues (its timings then use only
the tasks of the job that finished them).

Reports rollouts per hour, prefill tokens per task, decode tokens/s, peak RSS (results/bench_sampler.csv),
and the fraction of completions that are IDENTICAL to the naive run: naive and A1 draw with the same
per-(task, g) random streams, so with the default engine settings (FA off, f32 KV) A1 must reproduce
the naive completions exactly - shared-prefix reuse changes speed, not mu.
Plot: analysis/plots.py (rollouts per hour, naive vs A1 vs A1 + A2).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import runctl  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402

CONFIGS = {
    "naive":          ["--mode", "naive"],
    "A1":             [],
    "A1+A2":          ["--grammar"],
    "A1+A2 unified":  ["--grammar", "--kv-unified"],
    "A1 f16-KV FA":   ["--no-kv-f32", "--fa", "on"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--max-new", type=int, default=config.SAMPLER["max_new_tokens"])
    ap.add_argument("--g-sweep", type=int, nargs="+", default=None,
                    help="dense-family question: A1 (and A1 unified KV) at these G, written to results/bench_gsweep.csv; "
                         "G = 1 is one sequence at a time, i.e. what G separate runs would each do")
    args = ap.parse_args()
    if args.g_sweep:
        for g in args.g_sweep:
            CONFIGS[f"A1 G={g}"] = ["-G", str(g)]
            CONFIGS[f"A1 unified G={g}"] = ["-G", str(g), "--kv-unified"]
        args.configs = [f"{k} G={g}" for g in args.g_sweep for k in ("A1", "A1 unified")]
    outdir = config.DATA_DIR / "bench"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.configs:
        for rep in range(args.reps):
            out = outdir / f"{name.replace(' ', '_').replace('+', 'p')}_L{args.limit}_N{args.max_new}_rep{rep}.jsonl"
            cmd = [sys.executable, str(config.ROOT / "scripts" / "sample.py"), "--split", "train", "--limit", str(args.limit),
                   "--seed", "4242", "--max-new", str(args.max_new), "--out", str(out), *CONFIGS[name]]
            print("+", " ".join(cmd), flush=True)
            rc = runctl.run_children([cmd], logs=[str(out.with_suffix(".bench.log"))])[0]   # forwards SLURM's signal
            if rc == runctl.INCOMPLETE:          # time limit: sample.py kept its finished tasks; the rerun continues
                runctl.exit_incomplete(f"bench config {name} rep {rep} not finished")
            if rc != 0:
                sys.exit(f"{name} rep {rep} failed (rc={rc}); see {out.with_suffix('.bench.log')}")
            st = json.loads(out.with_suffix(".run.json").read_text())
            rows.append({"config": name, "rep": rep, "G": st.get("G"), "threads": st.get("threads"),
                         "rollouts_per_hour": st["rollouts_per_hour"],
                         "prefill_tokens_per_task": st["prefill_tokens_per_task"],
                         "decode_tok_per_s": st["decode_tok_per_s"], "generated_tok_per_s": st["generated_tok_per_s"],
                         "mean_completion_tokens": st["generated_tokens"] / st["completions"],
                         "peak_rss_gb": st["peak_rss_gb"], "swapped": st["swapped"], "mean_reward": st["mean_reward"],
                         "file": str(out)})
    # identical-completion check against naive (rep 0)
    base = {r["task_id"]: r for r in read_jsonl(outdir / f"naive_L{args.limit}_N{args.max_new}_rep0.jsonl")} if "naive" in args.configs else {}
    for r in rows:
        if not base or r["config"] == "naive":
            r["identical_to_naive"] = None
            continue
        same = tot = 0
        for x in read_jsonl(r["file"]):
            for a, b in zip(x["token_ids"], base[x["task_id"]]["token_ids"]):
                tot += 1
                same += a == b
        r["identical_to_naive"] = same / tot
    # every configuration must have sampled the same prompts (same few-shot block, model and chat date), or the
    # comparison mixes prompt effects into the sampler's: refuse to write a table from mixed runs
    keys = {}
    for r in rows:
        sj = json.loads(Path(r["file"]).with_suffix(".sampler.json").read_text())
        keys.setdefault((sj.get("env", {}).get("fewshot_k"), sj.get("model_sha256"), sj.get("chat_date")), []).append(r["config"])
    if len(keys) > 1:
        sys.exit(f"configurations sampled different prompts or models: {keys}")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (config.RESULTS_DIR / ("bench_gsweep.csv" if args.g_sweep else "bench_sampler.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'config':16s} {'rollouts/h':>11s} {'prefill/task':>13s} {'decode tok/s':>13s} {'RSS GB':>7s} {'same as naive':>14s}")
    for name in args.configs:
        rs = [r for r in rows if r["config"] == name]
        m = lambda k: statistics.mean(r[k] for r in rs)  # noqa: E731
        idn = rs[0]["identical_to_naive"]
        print(f"{name:16s} {m('rollouts_per_hour'):11.0f} {m('prefill_tokens_per_task'):13.0f} "
              f"{m('decode_tok_per_s'):13.1f} {max(r['peak_rss_gb'] for r in rs):7.2f} "
              f"{'-' if idn is None else f'{100 * idn:.0f}%':>14s}")


if __name__ == "__main__":
    main()
