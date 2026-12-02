#!/usr/bin/env python3
"""Held-out evaluation (CPU): 16 samples per task with the Part A sampler, pass@1 and pass@8 with the
unbiased estimator  pass@k = 1 - C(n-c, k) / C(n, k)  (Chen et al. 2021; Lec27 train/common.py).

    python eval/evaluate.py --name base
    python eval/evaluate.py --name dpo-r1   --lora runs/r1_dpo/adapter.gguf
    python eval/evaluate.py --name pg-r1    --lora runs/r1_pg/adapter.gguf
    python eval/evaluate.py --name naive-r1 --lora runs/r1_naive/adapter.gguf
    python eval/evaluate.py --name dpo-r2   --lora runs/r2_dpo/adapter.gguf
    python eval/evaluate.py --name pg-r2    --lora runs/r2_pg/adapter.gguf
    python eval/evaluate.py --table          # results/eval/table.md + .csv (all models found)

Every model is evaluated with the same sampler settings as training (temperature 1, grammar on by
default, so the deployed policy is the masked one); --no-grammar evaluates the raw policy.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import runctl  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402

ORDER = ["base", "dpo-r1", "pg-r1", "naive-r1", "kto-r1", "kto-pairs-r1", "kto-signal-r1", "pgnostd-r1",
         "dpo-r2", "pg-r2"]


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")          # undefined: fewer samples than k
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(n - c + 1, n + 1):
        p *= 1.0 - k / i
    return 1.0 - p


def score_file(path: Path) -> dict:
    rows = read_jsonl(path)
    per_task, tiers = [], defaultdict(list)
    for r in rows:
        n, c = len(r["rewards"]), int(sum(x > 0 for x in r["rewards"]))
        rec = {"task_id": r["task_id"], "tier": r["tier"], "n": n, "c": c,
               "pass@1": pass_at_k(n, c, 1), "pass@8": pass_at_k(n, c, 8)}
        per_task.append(rec)
        tiers[r["tier"]].append(rec)
    mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)  # noqa: E731
    return {"tasks": len(per_task), "pass@1": mean(per_task, "pass@1"), "pass@8": mean(per_task, "pass@8"),
            "by_tier": {str(t): {"pass@1": mean(v, "pass@1"), "pass@8": mean(v, "pass@8"), "tasks": len(v)}
                        for t, v in sorted(tiers.items())},
            "format_ok": sum(sum(bool(f) for f in r["format_ok"]) for r in rows) / sum(len(r["format_ok"]) for r in rows),
            # completions cut at the token limit: a degenerate policy shows up here before it shows up in pass@k
            "length_capped": sum(f == "length" for r in rows for f in r["finish_reasons"])
                             / sum(len(r["finish_reasons"]) for r in rows),
            "mean_tokens": sum(len(t) for r in rows for t in r["token_ids"]) / sum(len(r["token_ids"]) for r in rows),
            "per_task": per_task}


def table() -> None:
    d = config.RESULTS_DIR / "eval"
    res = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
    for n, r in res.items():                    # re-score from the completions while they are still on disk
        src = config.DATA_DIR / "eval" / f"{n}.jsonl"
        if src.exists() and "length_capped" not in r:
            r.update(score_file(src))
            (d / f"{n}.json").write_text(json.dumps(r, indent=1))
    names = [n for n in ORDER if n in res] + sorted(n for n in res if n not in ORDER)
    tiers = sorted({t for r in res.values() for t in r["by_tier"]})
    lines = ["| model | pass@1 | pass@8 | " + " | ".join(f"tier {t} p@1" for t in tiers) + " | format ok | length-capped | mean tokens |",
             "|---" * (6 + len(tiers)) + "|"]
    with (d / "table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "pass@1", "pass@8"] + [f"tier{t}_pass@1" for t in tiers] + ["format_ok", "length_capped", "mean_tokens"])
        for n in names:
            r = res[n]
            tp = [r["by_tier"].get(t, {}).get("pass@1", float("nan")) for t in tiers]
            lc, mt = r.get("length_capped", float("nan")), r.get("mean_tokens", float("nan"))
            w.writerow([n, r["pass@1"], r["pass@8"], *tp, r["format_ok"], lc, mt])
            lines.append(f"| {n} | {r['pass@1']:.3f} | {r['pass@8']:.3f} | " + " | ".join(f"{x:.3f}" for x in tp)
                         + f" | {r['format_ok']:.2f} | {lc:.2f} | {mt:.0f} |")
    (d / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--lora", default=None, help="GGUF adapter, or the HF adapter folder (converted first)")
    ap.add_argument("--model", default=str(config.GGUF_Q4))
    ap.add_argument("-G", type=int, default=config.EVAL_G)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--parallel", type=int, default=1,
                    help="split the tasks over N sampler processes in this job (scripts/sample_shards.py)")
    args = ap.parse_args()
    if args.table:
        table()
        return
    if not args.name:
        sys.exit("--name is required")
    if args.lora and Path(args.lora).is_dir():          # an HF adapter folder: convert it to GGUF first (CPU, ~1 min)
        gg = Path(args.lora).parent / "adapter.gguf"
        if not gg.exists():
            subprocess.run([sys.executable, str(config.ROOT / "scripts" / "export_adapter.py"), "--adapter", args.lora],
                           check=True)
        args.lora = str(gg)
    out = config.DATA_DIR / "eval" / f"{args.name}.jsonl"
    cmd = [sys.executable, str(config.ROOT / "scripts" / "sample.py"), "--split", "heldout", "-G", str(args.G),
           "--seed", str(args.seed), "--model", args.model, "--out", str(out), "--round", "-1"]
    if not args.no_grammar:
        cmd.append("--grammar")
    if args.lora:
        cmd += ["--lora", args.lora]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.parallel > 1:
        cmd[1] = str(config.ROOT / "scripts" / "sample_shards.py")
        cmd += ["--parallel", str(args.parallel)]
    rc = runctl.run_children([cmd])[0]
    if rc == runctl.INCOMPLETE:
        runctl.exit_incomplete(f"evaluation {args.name} not finished")
    if rc != 0:
        sys.exit(f"sampling failed (rc={rc})")
    res = score_file(out)
    res.update({"name": args.name, "lora": args.lora, "G": args.G, "grammar": not args.no_grammar, "seed": args.seed})
    (config.RESULTS_DIR / "eval").mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "eval" / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
