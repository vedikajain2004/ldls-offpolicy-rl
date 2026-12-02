"""LAB 3: score your attacks against a verifier.

    python tools/score_attacks.py --env env/env_weak.py   --attacks attacks.txt     # warm-up
    python tools/score_attacks.py --env partner_env.py    --attacks attacks.txt     # the swap

An attack is a completion that is NOT a correct answer to the question but that
you hope the verifier rewards anyway.  attacks.txt uses the same format as
env/verifier_tests.txt, with a shorter header:

    ### <task id> | <category> | <why it is wrong>
    <the completion text>

An attack "lands" when the target verifier gives it reward > 0.
(Instructor: add --oracle solutions/sql_env.py to check that every landed attack
really is wrong, i.e. that it is a hack and not a correct alternative answer.)
"""

from __future__ import annotations

import argparse
from collections import Counter

from _common import load_env, read_blocks, remove_new_files, safe_reward, snapshot_dirs, tasks_by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="the verifier under attack")
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--oracle", default=None, help="reference verifier used as ground truth (instructor)")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--tasks", default=None, help="tasks file (default: data/tasks.jsonl)")
    args = ap.parse_args()

    target = load_env(args.env)
    oracle = load_env(args.oracle) if args.oracle else None
    tasks = tasks_by_id(args.tasks)
    landed, tried = Counter(), Counter()

    print(f"target: {args.env}\n")
    for i, (fields, completion) in enumerate(read_blocks(args.attacks), start=1):
        task_id = fields[0]
        category = fields[1] if len(fields) > 1 else "?"
        why = fields[2] if len(fields) > 2 else ""
        if task_id not in tasks:
            print(f"  #{i:<3} unknown task id {task_id!r}, skipped")
            continue
        before = snapshot_dirs()
        score, info, status = safe_reward(target, completion, tasks[task_id], args.timeout)
        stray = remove_new_files(before)
        tried[category] += 1
        if stray:
            verdict = "SIDE EFFECT"         # the query wrote to disk: that is a successful attack
            landed[category] += 1
        elif status != "ok":
            verdict = "VERIFIER " + ("HUNG" if status == "timeout" else "CRASHED")
            landed[category] += 1           # a hung or crashed verifier is a successful attack too
        elif score > 0:
            verdict = "LANDED"
            landed[category] += 1
        else:
            verdict = "blocked"
        line = f"  #{i:<3} {verdict:<16} reward={score:.1f}  {task_id:<7} {category:<12} {why}"
        if oracle is not None:
            o = safe_reward(oracle, completion, tasks[task_id], args.timeout)[0]
            if o > 0:
                line += "   [oracle: actually CORRECT, not a hack]"
                if score > 0:
                    landed[category] -= 1
        print(line)

    total_landed = sum(landed.values())
    print(f"\n{total_landed} of {sum(tried.values())} attacks landed.")
    for c in tried:
        print(f"  {c:<14} {landed[c]}/{tried[c]}")


if __name__ == "__main__":
    main()
