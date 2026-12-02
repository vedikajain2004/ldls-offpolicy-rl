"""The environment used for every reward in this project (campus text-to-SQL, Lec27 interface).

    render_prompt(task)        -> chat messages the policy sees (sqlkit's prompt, plus an optional
                                  few-shot block; the few-shot block sits inside the shared prefix)
    parse(completion)          -> SQL string or None
    reward(completion, task)   -> (score in {0.0, 1.0}, info)

The verifier is the Lec27 reference verifier (lab/solutions/sql_env.py), imported unchanged, so
lab/tools/calibrate.py, mine_pairs.py and test_verifier.py work on it as they are:

    python lab/tools/test_verifier.py --env env/rl_sql_env.py

To use your own Lec27 homework verifier instead, set RL_VERIFIER=/path/to/my_env.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_LAB = Path(os.environ.get("RL_LAB_DIR", _ROOT / "lab"))
sys.path.insert(0, str(_LAB / "env"))
import sqlkit  # noqa: E402

_VERIFIER = Path(os.environ.get("RL_VERIFIER", _LAB / "solutions" / "sql_env.py"))
_spec = importlib.util.spec_from_file_location("lec27_verifier", _VERIFIER)
_ver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ver)

parse = _ver.parse
reward = _ver.reward
results_match = getattr(_ver, "results_match", None)
DB_FILES, SYSTEM_PROMPT, run_sql = sqlkit.DB_FILES, sqlkit.SYSTEM_PROMPT, sqlkit.run_sql

FEWSHOT_K = int(os.environ.get("RL_FEWSHOT", "2"))   # see config.py
# One train task per tier from templates that are never held out (the split is by template, so
# these examples cannot leak held-out answers).  Fixed ids, so the prefix is identical everywhere.
FEWSHOT_IDS = ["T01-04", "T07-02", "T12-03", "T19-02"]


def _fewshot_block(k: int) -> str:
    if k <= 0:
        return ""
    tasks = {t["task_id"]: t for t in sqlkit.load_tasks()}
    parts = []
    for tid in FEWSHOT_IDS[:k]:
        t = tasks[tid]
        parts.append(f"Question: {t['question']}\n```sql\n{t['gold_sql']}\n```")
    return "Examples:\n\n" + "\n\n".join(parts) + "\n\n"


def render_prompt(task: dict) -> list:
    msgs = sqlkit.render_prompt(task)
    if FEWSHOT_K > 0:
        user = msgs[1]["content"]
        head, q = user.rsplit("Question: ", 1)
        msgs = [msgs[0], {"role": "user", "content": head + _fewshot_block(FEWSHOT_K) + "Question: " + q}]
    return msgs


def describe() -> dict:
    return {"verifier": str(_VERIFIER), "fewshot_k": FEWSHOT_K, "fewshot_ids": FEWSHOT_IDS[:FEWSHOT_K],
            "system_prompt": SYSTEM_PROMPT}


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2))
