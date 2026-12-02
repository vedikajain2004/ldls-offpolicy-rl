"""LAB 4 (optional): turn the same rollouts into DPO preference pairs.

    python tools/mine_pairs.py --env env/my_env.py

For each task, the verifier splits the G sampled completions into correct and
wrong ones.  A pair is (chosen = a correct completion, rejected = a wrong one)
for the SAME prompt.  Tasks with no contrast (all right or all wrong) give no
pair -- they are exactly GRPO's zero-variance groups.

Length matching: if chosen answers are systematically longer (or shorter) than
rejected ones, DPO learns "be longer" as a shortcut.  We pair each chosen
completion with the wrong completion closest to it in length and drop pairs
whose lengths differ by more than --max-len-ratio.

Output: out/pairs.jsonl, one pair per line, in the conversational format that
TRL's DPOTrainer reads: {"prompt": [messages], "chosen": [msg], "rejected": [msg]}.
"""

from __future__ import annotations

import argparse
import random

from _common import DEFAULT_ROLLOUTS, OUT_DIR, load_env, read_jsonl, safe_reward, sqlkit, tasks_by_id, write_jsonl


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--rollouts", default=str(DEFAULT_ROLLOUTS))
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"])
    ap.add_argument("--pairs-per-task", type=int, default=2)
    ap.add_argument("--max-len-ratio", type=float, default=1.5)
    ap.add_argument("--out", default=str(OUT_DIR / "pairs.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default=None, help="tasks file (default: data/tasks.jsonl)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    env = load_env(args.env)
    render = getattr(env, "render_prompt", sqlkit.render_prompt)
    tasks = tasks_by_id(args.tasks)
    groups = [g for g in read_jsonl(args.rollouts)
              if g["task_id"] in tasks and (args.split == "all" or tasks[g["task_id"]]["split"] == args.split)]

    pairs, no_contrast, dropped = [], 0, 0
    naive_len = ([], [])          # (chosen lengths, rejected lengths) under random pairing
    matched_len = ([], [])
    for g in groups:
        task = tasks[g["task_id"]]
        scored = [(c, safe_reward(env, c, task)[0]) for c in g["completions"]]
        good = sorted({c for c, s in scored if s > 0}, key=len)
        bad = sorted({c for c, s in scored if s <= 0}, key=len)
        if not good or not bad:
            no_contrast += 1
            continue
        for c in good[: args.pairs_per_task]:
            naive_len[0].append(len(c))
            naive_len[1].append(len(rng.choice(bad)))
        unused = list(bad)
        for c in good[: args.pairs_per_task]:
            if not unused:
                break
            r = min(unused, key=lambda w: abs(len(w) - len(c)))
            if max(len(c), len(r)) > args.max_len_ratio * max(1, min(len(c), len(r))):
                dropped += 1
                continue
            unused.remove(r)
            matched_len[0].append(len(c))
            matched_len[1].append(len(r))
            pairs.append({
                "task_id": task["task_id"],
                "prompt": render(task),
                "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": r}],
            })

    write_jsonl(args.out, pairs)
    print(f"tasks: {len(groups)}   with contrast: {len(groups) - no_contrast}   no contrast (k=0 or k=G): {no_contrast}")
    print(f"pairs written: {len(pairs)} -> {args.out}   (dropped for length mismatch: {dropped})\n")
    print("mean length in characters        chosen   rejected")
    print(f"  random pairing               {mean(naive_len[0]):>8.0f}   {mean(naive_len[1]):>8.0f}")
    print(f"  length-matched pairing       {mean(matched_len[0]):>8.0f}   {mean(matched_len[1]):>8.0f}")


if __name__ == "__main__":
    main()
