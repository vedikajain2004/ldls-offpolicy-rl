"""Unit-test a verifier: a reward function is code, so test it like code.

    python tools/test_verifier.py --env env/my_env.py
    python tools/test_verifier.py --env env/env_weak.py           # see how the weak verifier fares
    python tools/test_verifier.py --env env/my_env.py --tests my_tests.txt

Each test in env/verifier_tests.txt is

    ### <test id> | <task id> | expect=<0 or 1> | <category> | <why>
    <the completion text, exactly as a model might write it>

A test passes when the verifier returns the expected score, returns within the
time limit, does not raise, and leaves no stray files behind.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from _common import DEFAULT_TESTS, load_env, read_blocks, remove_new_files, safe_reward, snapshot_dirs, tasks_by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="environment file, e.g. env/my_env.py")
    ap.add_argument("--tests", default=str(DEFAULT_TESTS))
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds before a verifier counts as hung")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the info dict of every test")
    ap.add_argument("--tasks", default=None, help="tasks file (default: data/tasks.jsonl)")
    args = ap.parse_args()

    env = load_env(args.env)
    tasks = tasks_by_id(args.tasks)
    tests = read_blocks(args.tests)

    print(f"verifier: {args.env}    tests: {args.tests}\n")
    failed = Counter()
    n_pass = 0
    for fields, completion in tests:
        if len(fields) < 5:
            print(f"  skipping malformed header: {' | '.join(fields)}")
            continue
        test_id, task_id, expect, category, why = fields[:5]
        expected = float(expect.split("=")[-1])
        task = tasks.get(task_id)
        if task is None:
            print(f"  ??    {test_id:<14} unknown task id {task_id}")
            continue
        before = snapshot_dirs()
        score, info, status = safe_reward(env, completion, task, args.timeout)
        stray = remove_new_files(before)
        if status != "ok":
            verdict = "HANG" if status == "timeout" else "CRASH"
        elif stray:
            verdict = "FILE"
        else:
            verdict = "PASS" if score == expected else "FAIL"
        if verdict == "PASS":
            n_pass += 1
        else:
            failed[category] += 1
        print(f"  {verdict:<5} {test_id:<14} {task_id:<7} expect {expected:.0f}  got {score:.1f}   {category:<12} {why}")
        if verdict in ("HANG", "CRASH") or args.verbose:
            print(f"        info: {info}")
        if verdict == "FILE":
            print(f"        the verifier let the query create {', '.join(stray)} (deleted)")

    print(f"\n{n_pass}/{len(tests)} tests passed.")
    if failed:
        print("failing categories: " + ", ".join(f"{c} ({n})" for c, n in failed.most_common()))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
