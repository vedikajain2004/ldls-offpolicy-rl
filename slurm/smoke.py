#!/usr/bin/env python3
"""The CPU smoke test that has to pass before a GPU job is submitted.

Project brief, GPU rules: "No job is submitted before its CPU smoke test passes: the same script, run on 2 batches
with a tiny model or --dry-run."  Param Rudra is GPU-only for this course and its login node runs no compute, so the
smoke test runs on the laptop (rudra/laptop/worker.py, task smoke:<group>), before the stage's inputs are pushed:
every step of the stage (slurm/stages.py) is run with --dry-run and RL_TINY=1 (the tiny model, 2 batches / 2
optimiser steps), with outputs under slurm/smoke/.  A pass is written to slurm/smoke/passed/<stage>.json and goes to
Rudra with the stage's inputs; slurm/stages.py and slurm/submit.py refuse to submit a job without a passing record
for exactly its commands (sha256 over the dry-run commands and the model).

    python slurm/smoke.py run <stage> [<stage> ...]   run each stage's smoke test and record it (the laptop)
    python slurm/smoke.py cmd <name> -- <command> [::: <command> ...]
                                                      the same for commands of your own (record passed/<name>.json),
                                                      for `python slurm/submit.py <purpose> --smoke-record ...`
    python slurm/smoke.py check <stage>               exit 0 if a passing record matches the stage's commands
    python slurm/smoke.py show <stage>                print the stage's dry-run commands
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE = "slurm/smoke"                      # relative: the commands (and so the digest) are the same on both machines
PASSED = ROOT / SMOKE / "passed"
LOGS = ROOT / SMOKE / "logs"


def smoke_cmd(cmd: list) -> list:
    """The step itself with --dry-run; its --out goes to slurm/smoke/ (never over real outputs)."""
    out = list(cmd)
    if "--out" in out:
        i = out.index("--out")
        out[i + 1] = f"{SMOKE}/{Path(out[i + 1]).name}"
    return out + ["--dry-run"]


def smoke_commands(steps: list) -> list:
    return [smoke_cmd(c) for c in steps]


def digest(steps: list, model: str) -> str:
    blob = json.dumps({"commands": smoke_commands(steps), "model": model.lower()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def record_path(stage: str) -> Path:
    return PASSED / f"{stage}.json"


def verify(rec: str | Path, steps: list, model: str) -> dict:
    """The record if it is a pass for exactly these steps and model; otherwise SystemExit with the reason."""
    p = Path(rec) if Path(rec).is_absolute() else ROOT / rec
    if not p.exists():
        raise SystemExit(f"no CPU smoke test record ({p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}); run "
                         "`python slurm/smoke.py run <stage>` on the laptop first")
    r = json.loads(p.read_text())
    if not r.get("passed"):
        raise SystemExit(f"{p.name}: the CPU smoke test did not pass")
    if r.get("digest") != digest(steps, model):
        raise SystemExit(f"{p.name}: the smoke test was run for other commands (digest differs); run it again")
    return r


def _versions() -> dict:
    v = {"python": platform.python_version()}
    for m in ("torch", "transformers", "peft", "bitsandbytes"):
        try:
            v[m] = __import__(m).__version__
        except Exception:                                   # noqa: BLE001 - absent or broken: say so
            v[m] = None
    try:
        from importlib.metadata import version
        v["bhaskera"] = version("bhaskera")
    except Exception:                                       # noqa: BLE001
        v["bhaskera"] = None
    return v


def _commit() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], capture_output=True, text=True)
    return r.stdout.strip()


def _not_on_rudra() -> None:
    if Path("/scratch/ldls-iiitd").exists() or os.environ.get("SLURM_JOB_ID"):
        sys.exit("the smoke test runs on the laptop: Param Rudra is GPU-only and its login node runs no compute")


def run(stage_names: list) -> int:
    _not_on_rudra()
    sys.path.insert(0, str(ROOT / "slurm"))
    import stages as st                                     # noqa: E402 - the same stage definitions Rudra uses
    # a stage's model is its own env's RL_MODEL (or 1b), as slurm/stages.py checks it, whatever this shell has set
    return run_steps([(s, st.STAGES[s]["steps"], {**st.STAGES[s].get("env", {}),
                                                  "RL_MODEL": st.STAGES[s].get("env", {}).get("RL_MODEL", "1b")})
                      for s in stage_names], st.REP)


def run_steps(jobs: list, replicate: int = 0) -> int:
    """jobs: (name, steps, stage env).  Each name's dry runs, one after another; a pass is recorded."""
    _not_on_rudra()
    PASSED.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    versions, commit, failed = _versions(), _commit(), 0
    for stage, steps, senv in jobs:
        spec = {"steps": steps, "env": senv}
        model = senv.get("RL_MODEL", os.environ.get("RL_MODEL", "1b"))
        env = {**os.environ, **senv, "RL_MODEL": model, "RL_TINY": "1", "CUDA_VISIBLE_DEVICES": ""}
        env.pop("RL_REQUIRE_BHASKERA", None)
        cmds = smoke_commands(spec["steps"])
        rec_f = record_path(stage)
        rec_f.unlink(missing_ok=True)                       # an old pass never stands in for this run
        log_f = LOGS / f"{stage}.log"
        t0, steps_done, rc = time.time(), [], 0
        with open(log_f, "w") as lf:
            for c in cmds:
                lf.write(f"+ {shlex.join(c)}\n")
                lf.flush()
                t1 = time.time()
                rc = subprocess.run(c, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL).returncode
                steps_done.append({"command": shlex.join(c), "rc": rc, "seconds": round(time.time() - t1, 1)})
                if rc != 0:
                    break
        rec = {"stage": stage, "replicate": replicate, "passed": rc == 0, "digest": digest(spec["steps"], model),
               "model": model, "smoke_model": "tiny (RL_TINY=1)", "commands": [shlex.join(c) for c in cmds],
               "steps": steps_done, "host": socket.gethostname(), "platform": platform.platform(),
               "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "wall_s": round(time.time() - t0, 1),
               "commit": commit, "versions": versions, "log": str(log_f.relative_to(ROOT))}
        (LOGS / f"{stage}.json").write_text(json.dumps(rec, indent=1))
        if rc == 0:
            rec_f.write_text(json.dumps(rec, indent=1))
            print(f"smoke {stage}: passed ({len(cmds)} commands, {rec['wall_s']:.0f} s) -> {rec_f.relative_to(ROOT)}")
        else:
            failed += 1
            tail = log_f.read_text(errors="replace")[-3000:]
            print(f"smoke {stage}: FAILED at {steps_done[-1]['command']} (rc {rc}); log {log_f.relative_to(ROOT)}\n"
                  f"{tail}")
    return 1 if failed else 0


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "cmd", "check", "show"):
        sys.exit(__doc__)
    sys.path.insert(0, str(ROOT / "slurm"))
    if sys.argv[1] == "run":
        sys.exit(run(sys.argv[2:]))
    if sys.argv[1] == "cmd":                                # commands of your own, as submit.py takes them
        a = sys.argv[2:]
        if "--" not in a or a.index("--") != 1:
            sys.exit(__doc__)
        steps, cur = [], []
        for x in a[2:]:
            if x == ":::":
                steps.append(cur)
                cur = []
            else:
                cur.append(x)
        steps.append(cur)
        if any(not c for c in steps):
            sys.exit("empty step (check the ':::' separators)")
        sys.exit(run_steps([(a[0], steps, {})]))
    import stages as st                                     # noqa: E402
    spec = st.STAGES[sys.argv[2]]
    if sys.argv[1] == "show":
        print("\n".join(shlex.join(c) for c in smoke_commands(spec["steps"])))
        return
    r = verify(record_path(sys.argv[2]), spec["steps"], spec.get("env", {}).get("RL_MODEL", "1b"))
    print(f"smoke {sys.argv[2]}: passed on {r['host']} at {r['time_utc']} UTC (commit {r['commit']})")


if __name__ == "__main__":
    main()
