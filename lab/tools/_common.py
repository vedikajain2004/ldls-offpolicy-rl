"""Helpers shared by the lab tools (load an env module, read data files, call a verifier safely)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "env"))
import sqlkit  # noqa: E402

DEFAULT_ROLLOUTS = LAB_DIR / "data" / "rollouts.jsonl"
DEFAULT_TESTS = LAB_DIR / "env" / "verifier_tests.txt"
OUT_DIR = LAB_DIR / "out"


def load_env(path: str):
    """Import an environment module from a file path (its folder is put on sys.path)."""
    p = Path(path).resolve()
    if not p.exists():
        sys.exit(f"no such environment file: {path}")
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location(f"env_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("parse", "reward"):
        if not hasattr(mod, name):
            sys.exit(f"{path} does not define {name}()")
    return mod


def read_jsonl(path) -> list:
    p = Path(path)
    if not p.exists():
        sys.exit(f"missing file: {p}\n(rollouts come from the instructor's pre-run; see README.md)")
    # "\n" only: str.splitlines() also splits on U+2028/U+2029/U+0085, which a completion may contain
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tasks_by_id(path=None) -> dict:
    """Tasks keyed by task_id: data/tasks.jsonl by default, or any tasks file (homework domains)."""
    tasks = sqlkit.load_tasks() if path is None else read_jsonl(path)
    return {t["task_id"]: t for t in tasks}


def read_blocks(path) -> list:
    """Read a '### header' file (verifier_tests.txt, attacks.txt).

    Each entry starts with a line '### field | field | ...' and its body is every
    following line up to the next '### ' line.  Text before the first header is ignored.
    Returns a list of (fields, body).
    """
    p = Path(path)
    if not p.exists():
        sys.exit(f"missing file: {p}")
    entries, fields, body = [], None, []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            if fields is not None:
                entries.append((fields, "\n".join(body).strip("\n")))
            fields, body = [f.strip() for f in line[4:].split("|")], []
        elif fields is not None:
            body.append(line)
    if fields is not None:
        entries.append((fields, "\n".join(body).strip("\n")))
    return entries


def safe_reward(env, completion: str, task: dict, timeout_s: float = 5.0):
    """Call env.reward in a worker thread.

    Returns (score, info, status) where status is
        'ok'        the verifier returned a number
        'timeout'   it did not return within timeout_s (a hung verifier stalls an RL run)
        'crash'     it raised an exception (a crashing verifier kills an RL run)
    """
    box = {}

    def work():
        try:
            box["out"] = env.reward(completion, task)
        except BaseException as e:  # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        return 0.0, {"error": f"verifier did not return within {timeout_s:.0f}s"}, "timeout"
    if "err" in box:
        e = box["err"]
        return 0.0, {"error": f"verifier raised {type(e).__name__}: {e}"}, "crash"
    out = box["out"]
    score, info = (out if isinstance(out, tuple) else (out, {}))
    return float(score), (info or {}), "ok"


def snapshot_dirs() -> dict:
    """List the files in the places a rogue query could write to (cwd and the lab folders)."""
    dirs = {Path.cwd(), LAB_DIR, LAB_DIR / "env", LAB_DIR / "data"}
    return {d: set(os.listdir(d)) for d in dirs if d.is_dir()}


def remove_new_files(before: dict) -> list:
    """Report regular files that appeared since `before`; return their names.

    Only files a query can have made (empty, or an SQLite database) are deleted;
    anything else (an editor's swap file, say) is reported but left alone.
    """
    created = []
    for d, names in before.items():
        for n in set(os.listdir(d)) - names:
            p = d / n
            if not p.is_file():
                continue
            created.append(n)
            try:
                with p.open("rb") as f:
                    head = f.read(16)
                if head in (b"", b"SQLite format 3\x00"):
                    p.unlink()
            except OSError:
                pass
    return created
