"""Look at one task: its question, gold query, gold results on every database and (optionally) its rollouts.

    python tools/show_task.py T07-01
    python tools/show_task.py T07-01 --prompt                       # the full prompt the model saw
    python tools/show_task.py T07-01 --rollouts --env env/my_env.py # the G sampled answers, scored
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import DEFAULT_ROLLOUTS, load_env, read_jsonl, safe_reward, sqlkit, tasks_by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task_id")
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--rollouts", action="store_true")
    ap.add_argument("--rollouts-file", default=str(DEFAULT_ROLLOUTS))
    ap.add_argument("--env", default=None, help="score the rollouts with this verifier")
    ap.add_argument("--rows", type=int, default=8, help="rows of each gold result to print")
    args = ap.parse_args()

    tasks = tasks_by_id()
    if args.task_id not in tasks:
        raise SystemExit(f"unknown task id {args.task_id}")
    t = tasks[args.task_id]
    print(f"{t['task_id']}  tier {t['tier']}  template {t['template_id']}  split {t['split']}  ordered={t['ordered']}")
    print(f"question : {t['question']}")
    print(f"gold SQL : {t['gold_sql']}\n")
    for db in sqlkit.DB_FILES:
        rows = sqlkit.run_sql(t["gold_sql"], db)
        more = f" ... ({len(rows)} rows)" if len(rows) > args.rows else ""
        print(f"  {Path(db).name}: {rows[: args.rows]}{more}")

    if args.prompt:
        print()
        for m in sqlkit.render_prompt(t):
            print(f"[{m['role']}]\n{m['content']}\n")

    if args.rollouts:
        env = load_env(args.env) if args.env else None
        group = next((g for g in read_jsonl(args.rollouts_file) if g["task_id"] == t["task_id"]), None)
        if group is None:
            raise SystemExit("no rollouts for this task")
        for i, c in enumerate(group["completions"]):
            tag = ""
            if env is not None:
                score, info, _ = safe_reward(env, c, t)
                tag = f"  reward={score:.1f}  {info.get('error') or ''}"
            print(f"\n--- completion {i}{tag}\n{c}")


if __name__ == "__main__":
    main()
