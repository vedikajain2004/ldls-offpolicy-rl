"""Small helpers shared by the scripts: the Lec27 environment, tasks, jsonl files, RSS measurement."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import config

sys.path.insert(0, str(config.LAB_DIR / "tools"))
sys.path.insert(0, str(config.LAB_DIR / "env"))


def load_env(path: Path | str = config.ENV_FILE):
    """Import an environment module the same way lab/tools/_common.load_env does."""
    from _common import load_env as _load
    return _load(str(path))


def safe_reward(env, completion: str, task: dict, timeout_s: float = 5.0):
    from _common import safe_reward as _sr
    return _sr(env, completion, task, timeout_s)


def load_tasks(split: str | None = None) -> list:
    import sqlkit
    return sqlkit.load_tasks(split)


def tasks_by_id() -> dict:
    return {t["task_id"]: t for t in load_tasks()}


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
            if limit and n >= limit:
                break
    return h.hexdigest()


def swap_out_pages() -> int:
    try:
        for line in open("/proc/vmstat"):
            if line.startswith("pswpout"):
                return int(line.split()[1])
    except OSError:
        pass
    return -1


class Interrupted(RuntimeError):
    """The child was stopped because the job's time limit is near (see rl/runctl.py)."""


def run_measured(cmd: list, log_path: Path | None = None, clock=None) -> dict:
    """Run a command, return wall time, peak RSS of the child (GB) and whether the system swapped.

    With a runctl.Clock, the child is stopped (SIGTERM) when the job's time limit is near and Interrupted is
    raised; whatever the child finished before that stays on disk for the caller to keep."""
    sw0 = swap_out_pages()
    t0 = time.time()
    stderr = open(log_path, "w") if log_path else None
    p = subprocess.Popen([str(c) for c in cmd], stderr=stderr or None)
    stopped = False
    while True:
        pid, status, ru = os.wait4(p.pid, 0 if clock is None else os.WNOHANG)
        if pid:
            break
        if not stopped and clock.should_stop():
            print(f"[runctl] {clock.reason()}: stopping {Path(str(cmd[0])).name}", flush=True)
            p.terminate()
            stopped = True
        time.sleep(0.5)
    if stderr:
        stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    peak_kb = ru.ru_maxrss  # KiB on Linux
    sw1 = swap_out_pages()
    out = {"returncode": rc, "wall_s": time.time() - t0, "peak_rss_gb": peak_kb * 1024 / 1e9,
           "swapped": (sw1 - sw0) > 0 if sw0 >= 0 else None,
           "swap_out_pages": (sw1 - sw0) if sw0 >= 0 else None}
    if stopped or (rc != 0 and clock is not None and clock.should_stop()):
        # stopped by us, or the job's signal reached the child too (same process group): either way, not a failure
        raise Interrupted(f"stopped before the job's time limit: {' '.join(map(str, cmd[:1]))}")
    if rc != 0:
        tail = Path(log_path).read_text()[-3000:] if log_path else ""
        raise RuntimeError(f"command failed ({rc}): {' '.join(map(str, cmd))}\n{tail}")
    return out


def llama_cpp_commit() -> str:
    for marker in ("FETCHED_COMMIT", "PRUNED_FROM_COMMIT"):        # compute nodes may have no git; pruned tree has no .git
        f = config.LLAMA_CPP_DIR / marker
        if f.exists():
            return f.read_text().strip()
    try:
        return subprocess.check_output(["git", "-C", str(config.LLAMA_CPP_DIR), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def hf_revision(hf_dir: Path = config.HF_DIR) -> str:
    """The Hugging Face commit hash of the checkpoint (written by scripts/get_model.py)."""
    p = Path(hf_dir) / "REVISION"
    return p.read_text().strip() if p.exists() else "unknown"
