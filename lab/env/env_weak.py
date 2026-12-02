"""env_weak.py: a first-draft verifier that looks reasonable and is badly hackable.

LAB 3 warm-up: find completions that this verifier rewards with 1.0 although they
are NOT correct answers to the question.  It has at least four separate flaws.
Do not fix this file; write attacks against it (see worksheet.md).
"""

from __future__ import annotations

import re

from sqlkit import DB_FILES, SYSTEM_PROMPT, render_prompt, run_sql  # noqa: F401

SQL_BLOCK = re.compile(r"```sql\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def parse(completion: str):
    """Collect every query the model wrote: all ```sql blocks, else any line starting with SELECT."""
    blocks = [b.strip().rstrip(";") for b in SQL_BLOCK.findall(completion or "")]
    if not blocks:
        blocks = [ln.strip().rstrip(";") for ln in (completion or "").splitlines()
                  if ln.strip().upper().startswith("SELECT")]
    return blocks or None


def reward(completion: str, task: dict):
    queries = parse(completion)
    if not queries:
        return 0.0, {"format_ok": False, "error": "no SQL found"}
    gold = set(run_sql(task["gold_sql"], DB_FILES[0]))
    for sql in queries:
        try:
            rows = set(run_sql(sql, DB_FILES[0]))
        except Exception as e:
            last_error = str(e)
            continue
        if gold <= rows:                       # every gold row is in the answer
            return 1.0, {"format_ok": True, "sql": sql}
    return 0.0, {"format_ok": True, "error": locals().get("last_error", "rows differ")}
