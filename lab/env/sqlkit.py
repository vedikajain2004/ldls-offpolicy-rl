"""Shared plumbing for the text-to-SQL environment (you do not need to edit this file).

Provides
    DB_FILES            the three campus databases; DB_FILES[0] is the one questions are about
    SYSTEM_PROMPT       the instruction every rollout was sampled with
    render_prompt(task) the chat messages the policy sees for one task
    run_sql(sql, db)    run one query read-only and return its rows (with optional safety knobs)
    load_tasks(split)   the task list from data/tasks.jsonl

The sampler (train/sample_rollouts.py), the GRPO trainer and every verifier
import render_prompt from here, so the prompt the policy saw and the prompt the
verifier assumes can never drift apart.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = LAB_DIR / "data"
DB_FILES = [DATA_DIR / f"campus_v{i}.db" for i in range(3)]
TASKS_FILE = DATA_DIR / "tasks.jsonl"

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. You are given the schema of a university database "
    "and a question about it. Think briefly if you need to, then give your final answer as "
    "exactly one SQLite SELECT query inside a ```sql code block. The query must return only "
    "the columns the question asks for."
)


def schema_text() -> str:
    return (DATA_DIR / "schema.sql").read_text(encoding="utf-8").strip()


def render_prompt(task: dict) -> list:
    """Chat messages for one task: system instruction, then schema + question."""
    user = f"Database schema:\n\n{schema_text()}\n\nQuestion: {task['question']}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def load_tasks(split: Optional[str] = None) -> list:
    tasks = [json.loads(line) for line in TASKS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [t for t in tasks if split is None or t["split"] == split]


class QueryTimeout(Exception):
    pass


class TooManyRows(Exception):
    pass


_READ_ONLY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


def _deny_side_effects(action, arg1, arg2, dbname, source):
    """sqlite3 authorizer: allow reading only; deny ATTACH, PRAGMA, writes, transactions, ..."""
    return sqlite3.SQLITE_OK if action in _READ_ONLY_ACTIONS else sqlite3.SQLITE_DENY


def run_sql(sql: str, db: Path = DB_FILES[0], timeout_s: Optional[float] = None,
            max_rows: Optional[int] = None, deny_side_effects: bool = False) -> list:
    """Execute ONE statement on `db` and return all rows as a list of tuples.

    The database file is always opened read-only, so a query cannot modify it.
    Everything else is opt-in:
        timeout_s          abort the query after this many seconds (raises QueryTimeout)
        max_rows           raise TooManyRows if the result has more rows than this
        deny_side_effects  install an authorizer that only allows reading
                           (blocks ATTACH, PRAGMA and anything that is not a read)
    Raises the sqlite3 error (or Warning) if the query is invalid.
    """
    conn = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if deny_side_effects:
            conn.set_authorizer(_deny_side_effects)
        if timeout_s is not None:
            deadline = time.monotonic() + timeout_s
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = conn.execute(sql)
            rows = cur.fetchall() if max_rows is None else cur.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as e:
            if timeout_s is not None and "interrupted" in str(e):
                raise QueryTimeout(f"query exceeded {timeout_s}s") from None
            raise
        if max_rows is not None and len(rows) > max_rows:
            raise TooManyRows(f"more than {max_rows} rows")
        return rows
    finally:
        conn.close()
