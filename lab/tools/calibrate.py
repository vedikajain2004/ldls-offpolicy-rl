"""LAB 2: calibrate task difficulty against the base model.

    python tools/calibrate.py --env env/my_env.py
    python tools/calibrate.py --env env/my_env.py --split heldout

data/rollouts.jsonl holds G completions per task, sampled from the base model
before class.  For every task we score all G completions with YOUR verifier and
count k = number judged correct.  GRPO's advantage is

    A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)

so a group with k = 0 (all wrong) or k = G (all right) has every A_i = 0 and
contributes no gradient.  Those tasks only cost generation time.  This tool
reports how many there are and writes the "keep" set (0 < k < G).

Outputs (in out/):  passrate_<split>.csv, passrate_hist_<split>.csv, keep_<split>.jsonl
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict

from _common import DEFAULT_ROLLOUTS, OUT_DIR, load_env, read_jsonl, safe_reward, tasks_by_id, write_jsonl


def bar(n: int, scale: float) -> str:
    return "#" * max(1 if n else 0, round(n * scale))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--rollouts", default=str(DEFAULT_ROLLOUTS))
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"])
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--tasks", default=None, help="tasks file (default: data/tasks.jsonl)")
    args = ap.parse_args()

    env = load_env(args.env)
    tasks = tasks_by_id(args.tasks)
    groups = [g for g in read_jsonl(args.rollouts)
              if g["task_id"] in tasks and (args.split == "all" or tasks[g["task_id"]]["split"] == args.split)]
    if not groups:
        raise SystemExit(f"no rollouts for split '{args.split}' in {args.rollouts}")
    G = max(len(g["completions"]) for g in groups)
    model = groups[0].get("model", "?")

    status, n_format, n_total = Counter(), 0, 0
    rows = []
    for g in groups:
        task = tasks[g["task_id"]]
        k = 0
        for c in g["completions"]:
            score, info, st = safe_reward(env, c, task, args.timeout)
            status[st] += 1
            n_total += 1
            n_format += bool(info.get("format_ok", False))
            k += score > 0
        rows.append({"task_id": task["task_id"], "tier": task["tier"], "split": task["split"],
                     "k": k, "G": len(g["completions"]), "pass_rate": round(k / len(g["completions"]), 4)})

    hist = Counter(r["k"] for r in rows)
    n = len(rows)
    all_wrong = sum(1 for r in rows if r["k"] == 0)
    all_right = sum(1 for r in rows if r["k"] == r["G"])
    keep = [r for r in rows if 0 < r["k"] < r["G"]]

    print(f"model: {model}   split: {args.split}   tasks: {n}   completions: {n_total}   G = {G}")
    print(f"format ok: {100 * n_format / n_total:.1f}%   verifier timeouts: {status['timeout']}   crashes: {status['crash']}")
    print(f"mean pass rate: {sum(r['pass_rate'] for r in rows) / n:.3f}\n")
    print(f"tasks by k = number of correct completions out of {G}:")
    scale = 50 / max(hist.values())
    for k in range(G + 1):
        print(f"  k={k:<2} {hist[k]:>4}  {bar(hist[k], scale)}")
    print(f"\nall wrong (k=0): {all_wrong:>4} ({100 * all_wrong / n:.0f}%)")
    print(f"all right (k=G): {all_right:>4} ({100 * all_right / n:.0f}%)")
    print(f"-> {100 * (all_wrong + all_right) / n:.0f}% of prompts give GRPO zero gradient.\n")

    by_tier = defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    print("tier   tasks   mean pass rate   zero-gradient")
    for t in sorted(by_tier):
        rs = by_tier[t]
        zv = sum(1 for r in rs if r["k"] in (0, r["G"]))
        print(f"  {t}    {len(rs):>4}        {sum(r['pass_rate'] for r in rs) / len(rs):.3f}          {100 * zv / len(rs):>3.0f}%")

    OUT_DIR.mkdir(exist_ok=True)
    with (OUT_DIR / f"passrate_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT_DIR / f"passrate_hist_{args.split}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "tasks"])
        w.writerows([(k, hist[k]) for k in range(G + 1)])
    write_jsonl(OUT_DIR / f"keep_{args.split}.jsonl", [tasks[r["task_id"]] for r in keep])
    print(f"\nkeep set (0 < k < G): {len(keep)} tasks -> out/keep_{args.split}.jsonl")
    print(f"per-task pass rates     -> out/passrate_{args.split}.csv")


if __name__ == "__main__":
    main()
