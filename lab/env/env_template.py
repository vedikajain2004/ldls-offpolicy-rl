"""Your text-to-SQL environment.  Copy this file to env/my_env.py and fill in the TODOs.

An environment for RL with verifiable rewards has three parts:
    render_prompt(task)       what the policy sees           (given: shared with the sampler)
    parse(completion)         where the answer is            (TODO 1)
    reward(completion, task)  is the answer right?           (TODO 2 and TODO 3)

A task is one line of data/tasks.jsonl, e.g.
    {"task_id": "T07-03", "question": "...", "gold_sql": "SELECT AVG(cgpa) FROM ...",
     "ordered": false, "tier": 2, "template_id": "T07", "split": "train"}

A completion is the raw text the model wrote, e.g.
    "We need the average CGPA ...\n```sql\nSELECT AVG(cgpa) FROM students WHERE ...;\n```"

Check your work with
    python tools/test_verifier.py --env env/my_env.py
"""

from __future__ import annotations

import re
from collections import Counter

from sqlkit import DB_FILES, SYSTEM_PROMPT, render_prompt, run_sql  # noqa: F401

# run_sql(sql, db) runs ONE statement on a database file (opened read-only) and returns
# a list of row tuples; it raises on invalid SQL.  Optional knobs you may want in LAB 3:
#     run_sql(sql, db, timeout_s=2.0, max_rows=1000, deny_side_effects=True)
# DB_FILES = [campus_v0.db, campus_v1.db, campus_v2.db]; the questions are about v0.


def parse(completion: str):
    """TODO 1: return the SQL query inside the LAST ```sql ... ``` block, or None if there is none.

    Strip whitespace and a trailing ';'.  Hint: re.findall(r"```sql(.*?)```", text, re.DOTALL | re.IGNORECASE)
    """
    raise NotImplementedError


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    """TODO 2: do two query results agree?

    * If `ordered` is False, row order does not matter but duplicates do: compare Counter(rows).
    * If `ordered` is True, compare the lists directly.
    * Floats: round to 4 decimals before comparing (AVG(...) vs SUM(...)/COUNT(...)).
    """
    raise NotImplementedError


def reward(completion: str, task: dict):
    """TODO 3: return (score, info) with score 1.0 if the completion answers the question, else 0.0.

    Steps: parse -> run your SQL and the gold SQL -> results_match -> score.
    Rules: never raise (wrap in try/except and return 0.0); put anything useful for
    debugging into the info dict, e.g. {"format_ok": ..., "sql": ..., "error": ...}.
    """
    raise NotImplementedError
