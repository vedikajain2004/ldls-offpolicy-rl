#!/usr/bin/env python3
"""Stage 2 (CPU): score -> calibrate -> mine pairs, with the unchanged Lec27 tools.

    python scripts/calibrate_round.py --rollouts data/r0/rollouts.jsonl --outdir data/r0

1. lab/tools/calibrate.py   pass rate per task, zero-gradient fraction, keep set (0 < k < G)
2. lab/tools/mine_pairs.py  length-matched DPO pairs (text, conversational format)
3. join the pairs back to the stored token ids (pairs_tok.jsonl), so DPO trains on exactly the tokens mu
   sampled (re-tokenising the text could give different ids)
4. round_stats.json: mean train reward, zero-variance fraction, completions each loss can learn from
If more than ~60% of tasks have k = 0 or k = G, the script says so: add a few-shot block to the shared
prefix (RL_FEWSHOT=2 ... re-sample) or retune the tiers, as the brief asks.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.data import completion_key  # noqa: E402
from rl.envutil import read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--pairs-per-task", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.outdir)
    (out / "calibration").mkdir(parents=True, exist_ok=True)
    env = str(config.ENV_FILE)
    tools = config.LAB_DIR / "tools"

    cal = subprocess.run([sys.executable, tools / "calibrate.py", "--env", env, "--rollouts", args.rollouts,
                          "--split", args.split], capture_output=True, text=True, check=True)
    (out / "calibration" / "calibrate_stdout.txt").write_text(cal.stdout)
    print(cal.stdout)
    for f in (f"passrate_{args.split}.csv", f"passrate_hist_{args.split}.csv", f"keep_{args.split}.jsonl"):
        shutil.copy2(config.LAB_DIR / "out" / f, out / "calibration" / f)

    pairs_txt = out / "pairs.jsonl"
    mp = subprocess.run([sys.executable, tools / "mine_pairs.py", "--env", env, "--rollouts", args.rollouts,
                         "--split", args.split, "--pairs-per-task", str(args.pairs_per_task), "--out", pairs_txt],
                        capture_output=True, text=True, check=True)
    (out / "mine_pairs_stdout.txt").write_text(mp.stdout)
    print(mp.stdout)

    rows = read_jsonl(args.rollouts)
    row_of = {r["task_id"]: (i, r) for i, r in enumerate(rows)}
    joined = []
    for p in read_jsonl(pairs_txt):
        ri, r = row_of[p["task_id"]]
        texts = r["completions"]
        ci = texts.index(p["chosen"][0]["content"])
        cj = texts.index(p["rejected"][0]["content"])
        joined.append({"task_id": p["task_id"], "chosen_key": completion_key(args.rollouts, ri, ci),
                       "rejected_key": completion_key(args.rollouts, ri, cj), "chosen_index": ci, "rejected_index": cj,
                       "chosen_len": len(r["token_ids"][ci]), "rejected_len": len(r["token_ids"][cj])})
    write_jsonl(out / "pairs_tok.jsonl", joined)

    tasks = [r for r in rows if r.get("split", args.split) == args.split]
    G = max(len(r["rewards"]) for r in tasks)
    ks = Counter(int(sum(x > 0 for x in r["rewards"])) for r in tasks)
    zero_var = (ks[0] + ks[G]) / len(tasks)
    signal_tasks = [r for r in tasks if 0 < sum(x > 0 for x in r["rewards"]) < G]
    stats = {
        "rollouts": args.rollouts, "tasks": len(tasks), "G": G,
        "mean_train_reward": sum(sum(r["rewards"]) for r in tasks) / sum(len(r["rewards"]) for r in tasks),
        "zero_variance_fraction": zero_var, "k_hist": {str(k): ks[k] for k in range(G + 1)},
        "keep_tasks": len(signal_tasks),
        "pairs": len(joined), "dpo_completions_used": len({(j["task_id"], j["chosen_index"]) for j in joined}
                                                          | {(j["task_id"], j["rejected_index"]) for j in joined}),
        "pg_completions_used": sum(len(r["rewards"]) for r in signal_tasks),
        "format_ok": _num(r"format ok: ([\d.]+)%", cal.stdout),
    }
    (out / "round_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))
    if zero_var > 0.6:
        print(f"\n!! {100 * zero_var:.0f}% of tasks have k = 0 or k = {G} (> 60%).  The brief asks you to retune: "
              f"re-sample with a few-shot block in the shared prefix, e.g.  RL_FEWSHOT=2 python scripts/sample.py ...")


def _num(pat, text):
    m = re.search(pat, text)
    return float(m.group(1)) / 100 if m else None


if __name__ == "__main__":
    main()
