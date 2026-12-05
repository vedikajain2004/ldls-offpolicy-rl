#!/usr/bin/env python3
"""Job chains: one logical job (a command) that may need several SLURM jobs because of the time limit.

A chain file slurm/chains/<purpose>-<time>.json holds the command, the sbatch options, the segment count,
the SLURM job ids so far, the jobs waiting on it and its status (queued, running, done, failed, stopped).
slurm/job.sbatch calls this script; slurm/submit.py creates chains and shows them (--status).

    chain.py cmd <chain>                      the current step's command as one shell string ('' when all done)
    chain.py step-done <chain> <warned>       mark the step done; exit 3 if another step should not start now
    chain.py describe <chain>                 one line for the job log
    chain.py deadline <chain> <start> <left>  unix time the job ends (from squeue's %L, else its time limit)
    chain.py begin <chain>                    the job started (or SLURM requeued it after a node failure)
    chain.py end <chain> <rc> <start>         record the segment; on exit 99 submit the next segment

A chain ends when its command exits 0 (done), exits with another code (failed), makes no progress in two
segments in a row, or loses three jobs in a row without a trace (node failures, out of memory): stopped.
"""
from __future__ import annotations

import contextlib
import csv
import datetime
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCOMPLETE = 99
# Course rule (instructor, 5 Dec): Param Rudra is for GPU jobs only.  Sampling and evaluation run on our laptops
# (rudra/laptop/worker.py); nothing in this repository may submit to the CPU partition.
CPU_OFF = ("Param Rudra is GPU-only for this course (instructor, 5 Dec): CPU jobs are not allowed. Sampling and "
           "evaluation run on the laptop (rudra/laptop/worker.py).")


def gpu_only(doc: dict) -> None:
    """Refuse any job that is not a GPU job on the GPU partition (checked before every sbatch)."""
    parts = [o.split("=", 1)[1] for o in doc.get("sbatch", []) if o.startswith("--partition=")]
    if doc.get("kind") != "gpu" or not any(o.startswith("--gres=gpu") for o in doc.get("sbatch", [])) \
            or any(p.strip().lower() in ("cpu", "standard", "shared") for p in parts):
        raise RuntimeError(CPU_OFF)
LOST_STATES = ("NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY", "OUT_OF_ME+", "FAILED", "PREEMPTED", "BOOT_FAIL",
               "DEADLINE", "REVOKED", "UNKNOWN")


@contextlib.contextmanager
def locked(path: Path):
    """Read-modify-write a chain file under an exclusive lock (several jobs may touch it).  The lock is a
    separate file and the new content replaces the old one atomically, so readers never see a half file."""
    path = Path(path)
    with open(path.with_name(path.name + ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        doc = json.loads(path.read_text())
        yield doc
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def parse_left(s: str) -> int | None:
    """squeue %L: [D-]HH:MM:SS, MM:SS or SS; UNLIMITED/NOT_SET/INVALID -> None."""
    s = (s or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(?:(\d+):)?(\d+)", s)
    if not m:
        return None
    d, a, b, c = m.groups()
    parts = [int(x) for x in (a, b) if x is not None] + [int(c)]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, mi, se = parts
    return int(d or 0) * 86400 + h * 3600 + mi * 60 + se


def parse_time(s: str) -> int:
    """sbatch --time value -> seconds: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS."""
    days, rest = (s.split("-", 1) if "-" in s else ("0", s))
    p = [int(x) for x in rest.split(":")]
    if "-" in s:
        p += [0] * (3 - len(p))                  # D-HH[:MM[:SS]]
        h, m, sec = p
    elif len(p) == 1:
        h, m, sec = 0, p[0], 0
    elif len(p) == 2:
        h, m, sec = 0, p[0], p[1]
    else:
        h, m, sec = p
    return int(days) * 86400 + h * 3600 + m * 60 + sec


def main_repo() -> Path:
    """A replicate (rudra/make_replicate.sh) records its GPU minutes in the main repository's gpu_budget.csv."""
    f = ROOT / ".main_repo"
    return Path(f.read_text().strip()) if (ROOT / "REPLICATE").exists() and f.exists() else ROOT


def budget_row(doc: dict, rc: int, minutes: int, outcome: str, job: str | None = None) -> None:
    gpu = doc["kind"] == "gpu"
    path = main_repo() / "gpu_budget.csv" if gpu else ROOT / "slurm/logs/cpu_jobs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "job_id", "purpose", "minutes", "outcome", "command"])
        # every GPU minute counts, failed and stopped segments included (project rule)
        w.writerow([datetime.date.today().isoformat(), job or os.environ.get("SLURM_JOB_ID", "?"),
                    f"{doc['purpose']}#{doc['segment']}", minutes, outcome,
                    " ::: ".join(shlex.join(c) for c in steps(doc))])


def clean_env() -> dict:
    """Environment for an sbatch issued from inside a job: drop this job's SLURM_* variables."""
    return {k: v for k, v in os.environ.items() if not (k.startswith("SLURM_") or k.startswith("SBATCH_"))}


RUNTIME_RL_VARS = ("RL_PROGRESS_FILE", "RL_DEADLINE", "RL_NEXT_STEP_MIN_S")   # set per job, never part of a chain


def rl_env(environ) -> dict:
    """The RL_* settings that define what a chain computes (model, few-shot prompt, threads, ...)."""
    return {k: v for k, v in environ.items() if k.startswith("RL_") and k not in RUNTIME_RL_VARS}


def sbatch(doc: dict, chain: Path, env: dict | None = None) -> str:
    gpu_only(doc)
    args = ["sbatch", "--parsable", *doc["sbatch"]]
    if doc.get("after"):
        args.append(f"--dependency=afterok:{doc['after']}")
    env = dict(env or os.environ)
    if "rl_env" in doc:                     # sbatch exports this environment: give it the chain's own RL_* settings
        env = {k: v for k, v in env.items() if not k.startswith("RL_") or k in RUNTIME_RL_VARS}
        env.update(doc["rl_env"])
    r = subprocess.run([*args, str(ROOT / "slurm" / "job.sbatch"), str(chain)], cwd=ROOT, stdin=subprocess.DEVNULL,
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"sbatch failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip().split(";")[0]


def move_dependents(doc: dict, new_job: str) -> None:
    """Jobs submitted with --after <this chain> now wait for the new segment instead of the stopped one."""
    for dep in doc.get("dependents", []):
        r = subprocess.run(["scontrol", "update", f"JobId={dep}", f"Dependency=afterok:{new_job}"],
                           capture_output=True, text=True)
        print(f"[chain] job {dep} now waits for {new_job}"
              + ("" if r.returncode == 0 else f"  (scontrol failed: {r.stderr.strip()} - fix it by hand)"))


def progress_units() -> int | None:
    """Units the program reported before stopping early (rl/runctl.py); None if it reported nothing."""
    f = os.environ.get("RL_PROGRESS_FILE")
    if not f or not os.path.exists(f):
        return None
    try:
        return sum(int(x) for x in open(f).read().split())
    except ValueError:
        return None


def next_segment(doc: dict, chain: Path, env: dict | None = None) -> str:
    """Submit the chain's next segment (caller holds the lock); returns an outcome note."""
    seg = doc["segment"]
    hist = doc.get("history", [])
    stalled = len(hist) >= 2 and all(h.get("units") == 0 for h in hist[-2:])
    lost = len(hist) >= 3 and all(h.get("rc") is None for h in hist[-3:])
    if seg >= doc["max_segments"]:
        doc["status"] = "stopped"
        return f"MAX_SEGMENTS={doc['max_segments']} reached"
    if stalled:
        doc["status"] = "stopped"
        return "no progress in two segments in a row"
    if lost:
        doc["status"] = "stopped"
        return "three jobs in a row were lost (node failure / out of memory?)"
    doc["segment"] = seg + 1
    try:
        # no --after on later segments: the upstream job is long done (and maybe purged from SLURM)
        new = sbatch({**doc, "after": None}, chain, env=env)
    except Exception as e:                  # e.g. sbatch not allowed on compute nodes: resubmit from the login node
        doc["segment"] = seg
        doc["status"] = "needs-resume"
        print(f"[chain] {e}\n[chain] run on the login node:  python slurm/submit.py --resume {chain}")
        return "resubmission failed"
    doc["jobs"].append(new)
    doc["status"] = "queued"
    move_dependents(doc, new)
    print(f"[chain] segment {seg + 1} submitted as job {new}")
    return f"resubmitted as {new}"


def begin(chain: Path) -> None:
    with locked(chain) as doc:
        doc["status"] = "running"
        doc["current"] = {"job": os.environ.get("SLURM_JOB_ID", "?"), "start": time.time(),
                          "node": os.environ.get("SLURMD_NODENAME", ""),
                          "restart": int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0)}


def end(chain: Path, rc: int, start: float) -> None:
    secs = time.time() - start
    minutes = int((secs + 59) // 60)
    units = progress_units()
    with locked(chain) as doc:
        seg = doc["segment"]
        doc.pop("current", None)
        doc.setdefault("history", []).append({"job": os.environ.get("SLURM_JOB_ID", "?"), "segment": seg,
                                              "rc": rc, "minutes": round(secs / 60, 1), "units": units})
        if rc == 0:
            doc["status"], outcome = "done", "ok"
        elif rc == INCOMPLETE:
            outcome = "incomplete; " + next_segment(doc, chain, env=clean_env())
        elif rc == 130:
            doc["status"], outcome = "cancelled", "cancelled (scancel)"
        else:
            doc["status"], outcome = "failed", f"failed(rc={rc})"
        budget_row({**doc, "segment": seg}, rc, minutes, outcome)


def heal(squeue_ids: set) -> list:
    """Chains whose job vanished without recording its end (node failure, killed at a hard limit, out of
    memory): record the loss and submit the next segment, which resumes from the last saved state."""
    notes = []
    chains = ROOT / "slurm" / "chains"
    for path in sorted(chains.glob("*.json")) if chains.exists() else []:
        d = load(path)
        if d.get("kind") != "gpu":
            continue                        # CPU chains are never resubmitted (Rudra is GPU-only)
        if d["status"] not in ("queued", "running") or not d["jobs"] or d["jobs"][-1] in squeue_ids:
            continue
        job = d["jobs"][-1]
        state, elapsed = sacct_state(job)
        if state in ("PENDING", "RUNNING", "REQUEUED", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED"):
            continue                        # squeue raced with the job's start or end
        with locked(path) as doc:
            if doc["status"] not in ("queued", "running") or doc["jobs"][-1] != job:
                continue                    # the job recorded its own end meanwhile
            if state.startswith("CANCELLED"):
                doc["status"] = "cancelled"
                notes.append(f"{path.name}: job {job} was cancelled; `--resume` continues it if that was not you")
                continue
            if state.startswith("COMPLETED"):
                doc["status"] = "done"
                notes.append(f"{path.name}: job {job} completed (its end was not recorded)")
                continue
            seg = doc["segment"]
            doc.pop("current", None)
            doc.setdefault("history", []).append({"job": job, "segment": seg, "rc": None, "state": state,
                                                  "minutes": round(elapsed / 60, 1), "units": None})
            outcome = f"lost ({state}); " + next_segment(doc, path, env=clean_env())
            budget_row({**doc, "segment": seg}, -1, int((elapsed + 59) // 60), outcome, job=job)
            notes.append(f"{path.name}: job {job} {state} -> {outcome}")
    return notes


def sacct_state(job: str) -> tuple:
    """(State, elapsed seconds) of a finished job from sacct; ("UNKNOWN", 0) without accounting."""
    try:
        r = subprocess.run(["sacct", "-n", "-X", "-P", "-j", job, "-o", "State,ElapsedRaw"],
                           capture_output=True, text=True, timeout=60)
        line = r.stdout.strip().splitlines()[0]
        st, el = line.split("|")[:2]
        return st.split()[0], float(el or 0)
    except Exception:
        return "UNKNOWN", 0.0


NEXT_STEP_MIN_S = float(os.environ.get("RL_NEXT_STEP_MIN_S", 240))   # do not start a step with less time left


def steps(d: dict) -> list:
    return d.get("steps") or [d["cmd"]]


def step_done(chain: Path, warned: bool) -> int:
    with locked(chain) as doc:
        doc["step"] = doc.get("step", 0) + 1
        more = doc["step"] < len(steps(doc))
    f = os.environ.get("RL_PROGRESS_FILE")
    if f:
        with open(f, "a") as fh:
            fh.write("1\n")                     # a finished step is progress
    if not more:
        return 0
    left = float(os.environ.get("RL_DEADLINE", "0") or 0) - time.time()
    if warned or (os.environ.get("RL_DEADLINE") and left < NEXT_STEP_MIN_S):
        print(f"[chain] step done; {left:.0f} s left: the next step starts in the next segment")
        return 3
    return 0


def main() -> None:
    what, chain = sys.argv[1], Path(sys.argv[2])
    if what == "cmd":
        d = load(chain)
        st = steps(d)
        print(shlex.join(st[d.get("step", 0)]) if d.get("step", 0) < len(st) else "")
    elif what == "step-done":
        sys.exit(step_done(chain, sys.argv[3] == "1"))
    elif what == "describe":
        d = load(chain)
        print(f"{d['purpose']} ({d['kind']}), segment {d['segment']}, step {d.get('step', 0) + 1}/{len(steps(d))}")
    elif what == "begin":
        begin(chain)
    elif what == "deadline":
        d = load(chain)
        start = float(sys.argv[3])
        left = parse_left(sys.argv[4] if len(sys.argv) > 4 else "")
        print(int(time.time() + left) if left else int(start + parse_time(d["time"])))
    elif what == "end":
        end(chain, int(sys.argv[3]), float(sys.argv[4]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
