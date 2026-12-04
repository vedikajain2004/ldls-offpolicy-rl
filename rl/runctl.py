"""Run control for jobs that may hit the SLURM time limit (40 min on Param Rudra).

Every long job (prepass, training, async trainer) works in small units and calls `should_stop()` between
them.  It returns True when
  * SLURM sent the warning signal (slurm/job.sbatch asks for `--signal=B:USR1@180`, i.e. 3 minutes early), or
  * the job's deadline (RL_DEADLINE, unix seconds, exported by slurm/job.sbatch) is closer than the safety
    margin (twice the slowest unit seen so far, at least 90 s), so the next unit might not finish.
The job then saves its state and exits with code INCOMPLETE (99).  slurm/chain.py resubmits the same
command, which resumes from the saved state.  Exit 0 = finished, anything else = failed (no resubmission).

A job can also die without warning (node failure, a shorter limit than expected, out of memory).  For that,
long programs also save on a timer (`Clock.every`), so a hard kill loses at most a few minutes, and
`slurm/submit.py --heal` resubmits chains whose job vanished.  The number of units a job finished is
appended to RL_PROGRESS_FILE, so the chain can tell a slow job from one that makes no progress at all.
"""
from __future__ import annotations

import os
import signal
import sys
import time

INCOMPLETE = 99
_flag = {"signal": None}
_units = {"n": 0}


def note_progress(n: int = 1) -> None:
    """Count finished units (tasks, batches, steps); reported to the job chain when the job stops early."""
    _units["n"] += n


def _handler(signum, _frame):
    _flag["signal"] = signum


def install() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM):
        try:
            signal.signal(s, _handler)
        except (ValueError, OSError):
            pass


class Clock:
    """Tracks the slowest unit so the safety margin adapts to the job."""

    def __init__(self, min_margin: float = 90.0):
        self.deadline = float(os.environ.get("RL_DEADLINE", "0") or 0)
        self.min_margin = float(os.environ.get("RL_MIN_MARGIN_S", min_margin))   # override: tests only
        self.slowest = 0.0
        self._t = time.time()
        install()

    def tick(self) -> None:
        """Call after each finished unit."""
        now = time.time()
        self.slowest = max(self.slowest, now - self._t)
        self._t = now
        note_progress(1)

    def every(self, minutes: float, key: str = "save") -> bool:
        """True once every `minutes` (per key): for periodic saves that survive a hard kill."""
        marks = self.__dict__.setdefault("_marks", {})
        now = time.time()
        if now - marks.setdefault(key, now) >= minutes * 60:
            marks[key] = now
            return True
        return False

    def should_stop(self) -> bool:
        if _flag["signal"] is not None:
            return True
        if self.deadline:
            return time.time() + max(self.min_margin, 2 * self.slowest) > self.deadline
        return False

    def reason(self) -> str:
        if _flag["signal"] is not None:
            return f"signal {_flag['signal']}"
        left = self.deadline - time.time()
        return f"{left:.0f} s left, next unit may take {max(self.min_margin, 2 * self.slowest):.0f} s"


def report_progress() -> None:
    f = os.environ.get("RL_PROGRESS_FILE")
    if f:
        try:
            with open(f, "a") as fh:
                fh.write(f"{_units['n']}\n")
        except OSError:
            pass


def exit_incomplete(msg: str) -> None:
    report_progress()
    print(f"[runctl] stopping early ({msg}); state saved, exit {INCOMPLETE} -> the job script resubmits", flush=True)
    sys.stdout.flush()
    sys.exit(INCOMPLETE)


def run_children(cmds: list, logs: list | None = None, env: dict | None = None) -> list:
    """Run commands in parallel, forwarding SLURM's warning signal (USR1) and TERM to all of them; return their
    exit codes.  A wrapper that starts other python scripts must use this, otherwise the signal would kill the
    wrapper and leave its children running without a chance to save their state."""
    import subprocess

    procs = []
    for i, c in enumerate(cmds):
        out = open(logs[i], "a") if logs else None
        procs.append(subprocess.Popen([str(x) for x in c], stdout=out, stderr=subprocess.STDOUT if out else None, env=env))

    def forward(signum, _frame):
        _flag["signal"] = signum
        for p in procs:
            if p.poll() is None:
                p.send_signal(signum)

    old = {s: signal.signal(s, forward) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        return [p.wait() for p in procs]
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def combined_exit(codes: list) -> int:
    """0 if all finished, INCOMPLETE if none failed but some stopped early, else the first failure."""
    bad = [c for c in codes if c not in (0, INCOMPLETE)]
    if bad:
        return bad[0]
    return INCOMPLETE if INCOMPLETE in codes else 0
