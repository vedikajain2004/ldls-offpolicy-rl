"""SMOKE TESTS ONLY: a weak verifier for the tiny random model, so the pipeline sees reward variance.

reward = 1 if the last ```sql block parses and runs on campus_v0, else 0.  This is NOT the project's
verifier (that is the Lec27 one in env/rl_sql_env.py); it is used only with RL_TINY=1 via
RL_VERIFIER=tests/tiny_verifier.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_LAB = Path(os.environ.get("RL_LAB_DIR", Path(__file__).resolve().parent.parent / "lab"))
sys.path.insert(0, str(_LAB / "env"))
from sqlkit import DB_FILES, run_sql  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("ref", _LAB / "solutions" / "sql_env.py")
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
parse = _ref.parse


def reward(completion: str, task: dict):
    sql = parse(completion)
    if sql is None:
        return 0.0, {"format_ok": False}
    try:
        run_sql(sql, DB_FILES[0], timeout_s=1.0, max_rows=1000, deny_side_effects=True)
        return 1.0, {"format_ok": True, "sql": sql}
    except Exception as e:  # noqa: BLE001
        return 0.0, {"format_ok": True, "error": str(e)[:200]}
