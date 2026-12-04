#!/usr/bin/env python3
"""Submit a job chain on Param Rudra.  GPU jobs run their CPU smoke test first (project rule).

    python slurm/submit.py [--cpu] <purpose> [--after JOBID] [--skip-smoke] [--time HH:MM:SS] [--exclusive] -- <command ...>
    (--exclusive: the whole node, for timing measurements that other jobs on the node would disturb)
    python slurm/submit.py <purpose> -- <command 1> ::: <command 2> ::: ...   # steps in order, one queue slot
    python slurm/submit.py --status                 # every chain: status, segments, jobs
    python slurm/submit.py --resume <chain.json>    # resubmit a stopped / cancelled / needs-resume chain
    python slurm/submit.py --heal                   # resubmit chains whose job vanished (node failure, ...);
                                                    # every submit.py call does this first anyway

    python slurm/submit.py --cpu r0-sample -- python scripts/sample_shards.py --parallel 4 --split train \\
           --round 0 --grammar --out data/r0/rollouts.jsonl
    python slurm/submit.py prepass1 -- python -m rl.prepass --rollouts data/r0/rollouts.jsonl --out data/r0/prepass_base.pt
    python slurm/submit.py r1-pg --after <prepass job id> -- python -m rl.train --loss pg ...

Partition, time limit, cores, memory, reservation, QoS and account come from slurm/site.env.  Every job is a
chain: when it reaches the time limit it saves its state, exits 99 and the next segment continues (see
slurm/job.sbatch, slurm/chain.py).  --after waits for a whole chain, not just its first job.

GPU jobs: the smoke test is the SAME command with --dry-run and RL_TINY=1 (tiny model, CPU, 2 batches),
written to a scratch output folder, run through srun on the CPU partition (login nodes kill compute work).
If it fails, nothing is submitted.  --skip-smoke is for a command that already passed; it is recorded.
"""
from __future__ import annotations

import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "slurm"))
import chain as chainlib  # noqa: E402

CHAINS = ROOT / "slurm" / "chains"
LOGS = ROOT / "slurm" / "logs"


def site() -> dict:
    f = ROOT / "slurm" / "site.env"
    if not f.exists():
        sys.exit("slurm/site.env is missing: cp slurm/site.env.example slurm/site.env, then fill it in (README R2)")
    env = {}
    for line in f.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def common_opts(s: dict, kind: str) -> list:
    out = []
    res = s.get(f"{kind.upper()}_RESERVATION") or s.get("RESERVATION", "")
    for flag, val in (("--reservation", res), ("--qos", s.get("QOS", "")), ("--account", s.get("ACCOUNT", ""))):
        if val:
            out.append(f"{flag}={val}")
    return out


def warning_lead(limit_s: int) -> int:
    """Seconds before the limit that SLURM warns the job: 3 min for 40-min jobs, 90 s for 10-min jobs."""
    return int(min(180, max(60, 0.15 * limit_s)))


def sbatch_opts(s: dict, kind: str, purpose: str, time_limit: str) -> list:
    k = kind.upper()
    lead = warning_lead(chainlib.parse_time(time_limit))
    opts = [f"--job-name=rl-{purpose}", f"--partition={s[f'{k}_PARTITION']}", f"--time={time_limit}",
            f"--signal=B:USR1@{lead}", f"--cpus-per-task={s[f'{k}_CPUS']}"]
    if s.get(f"{k}_MEM"):                       # Rudra's SLURM does not track memory: leave it empty there
        opts.append(f"--mem={s[f'{k}_MEM']}")
    if kind == "gpu":
        opts.append(f"--gres={s['GPU_GRES']}")
    return opts + common_opts(s, kind)


def smoke_cmd(cmd: list) -> list:
    out = list(cmd)
    for flag in ("--out",):                       # never let the smoke test overwrite real outputs
        if flag in out:
            i = out.index(flag)
            out[i + 1] = str(ROOT / "slurm" / "smoke" / Path(out[i + 1]).name)
    return out + ["--dry-run"]


def run_smoke(cmds: list, s: dict) -> int:
    scs = [smoke_cmd(c) for c in cmds]
    inner = (f"source {shlex.quote(str(ROOT / 'slurm' / 'job_env.sh'))} >/dev/null 2>&1; export RL_TINY=1; "
             + " && ".join(shlex.join(sc) for sc in scs))
    if shutil.which("srun") and not os.environ.get("RL_SMOKE_LOCAL"):
        launcher = ["srun", f"--partition={s['CPU_PARTITION']}", "--nodes=1", "--ntasks=1",
                    f"--cpus-per-task={s['SMOKE_CPUS']}", f"--time={s['SMOKE_TIME']}", "--job-name=rl-smoke",
                    *common_opts(s, "cpu")]
    else:                                          # laptop / CI: no SLURM here
        launcher = []
    for sc in scs:
        print("CPU smoke test:", shlex.join(sc), flush=True)
    # stdin=DEVNULL: srun forwards stdin to the task, and when this script is itself fed to bash on stdin
    # (ssh host bash -s < script) the smoke test would swallow the rest of that script
    return subprocess.run([*launcher, "bash", "-c", inner], cwd=ROOT, stdin=subprocess.DEVNULL).returncode


def partition_limit(part: str) -> int | None:
    """The partition's MaxTime in seconds (sinfo %l), None if unknown or unlimited."""
    if not shutil.which("sinfo"):
        return None
    r = subprocess.run(["sinfo", "-h", "-p", part, "-o", "%l"], capture_output=True, text=True)
    vals = [chainlib.parse_left(x) for x in r.stdout.split()]
    vals = [v for v in vals if v]
    return min(vals) if vals else None


def squeue_ids() -> set | None:
    if not shutil.which("squeue"):
        return None
    r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %T"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    alive = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD",
             "REQUEUE_FED", "RESIZING", "STAGE_OUT", "SIGNALING")
    return {ln.split()[0] for ln in r.stdout.splitlines() if len(ln.split()) > 1 and ln.split()[1] in alive}


def heal(verbose: bool = False) -> None:
    ids = squeue_ids()
    if ids is None:
        return
    for note in chainlib.heal(ids):
        print("[heal]", note)
    if verbose:
        print("[heal] checked every chain")


def chain_of_job(job: str) -> Path | None:
    for p in sorted(CHAINS.glob("*.json")):
        if job in chainlib.load(p)["jobs"]:
            return p
    return None


def submit_chain(path: Path) -> str:
    with chainlib.locked(path) as doc:
        job = chainlib.sbatch(doc, path)
        doc["jobs"].append(job)
        doc["status"] = "queued"
    return job


def status() -> None:
    q = {}
    if shutil.which("squeue"):
        r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %T %M %L %R"],
                           capture_output=True, text=True)
        q = {ln.split()[0]: " ".join(ln.split()[1:]) for ln in r.stdout.splitlines() if ln.strip()}
    for p in sorted(CHAINS.glob("*.json")):
        d = chainlib.load(p)
        last = d["jobs"][-1] if d["jobs"] else "-"
        n = len(chainlib.steps(d))
        print(f"{p.name:44s} {d['status']:13s} seg {d['segment']:<3d} step {min(d.get('step', 0) + 1, n)}/{n}  "
              f"job {last} {q.get(last, '')}")


def main() -> None:
    argv = sys.argv[1:]
    heal(verbose=argv[:1] == ["--heal"])        # every call first repairs chains whose job vanished
    if argv[:1] == ["--heal"]:
        return
    if argv[:1] == ["--status"]:
        return status()
    if argv[:1] == ["--resume"]:
        path = Path(argv[1])
        doc = chainlib.load(path)
        if doc["status"] not in ("needs-resume", "stopped", "failed", "cancelled"):
            sys.exit(f"{path.name} is {doc['status']}; nothing to resume")
        with chainlib.locked(path) as d:
            d["segment"] += 1
            d["max_segments"] = max(d["max_segments"], d["segment"])
            d["after"] = None
        job = submit_chain(path)
        chainlib.move_dependents(chainlib.load(path), job)
        print(f"{path.name}: segment {doc['segment'] + 1} submitted as job {job}")
        return
    if "--" not in argv or argv.index("--") < 1:
        sys.exit(__doc__)
    head, cmd = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    # several steps, run one after another in the same job:  -- cmd1 ... ::: cmd2 ... ::: cmd3 ...
    steps, cur = [], []
    for a in cmd:
        if a == ":::":
            steps.append(cur)
            cur = []
        else:
            cur.append(a)
    steps.append(cur)
    if any(not st for st in steps):
        sys.exit("empty step (check the ':::' separators)")
    kind = "cpu" if "--cpu" in head else "gpu"
    head = [a for a in head if a != "--cpu"]
    purpose, opts = head[0], head[1:]
    skip = "--skip-smoke" in opts or kind == "cpu"
    after = opts[opts.index("--after") + 1] if "--after" in opts else None
    s = site()
    time_limit = opts[opts.index("--time") + 1] if "--time" in opts else s["TIME"]
    cap = partition_limit(s[f"{kind.upper()}_PARTITION"])
    if cap and chainlib.parse_time(time_limit) > cap:      # e.g. the limit went back to 10 minutes
        time_limit = f"{cap // 3600:02d}:{cap % 3600 // 60:02d}:{cap % 60:02d}"
        print(f"note: the {kind} partition allows {time_limit} per job; using that (chains make up the rest)")
    for d in (LOGS, CHAINS, ROOT / "slurm" / "smoke"):
        d.mkdir(parents=True, exist_ok=True)

    if kind == "gpu" and not skip:
        rc = run_smoke(steps, s)
        if rc != 0:
            sys.exit(f"smoke test FAILED (rc={rc}); not submitting")
        print("smoke test passed")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = CHAINS / f"{purpose}-{stamp}.json"
    doc = {"purpose": purpose, "kind": kind, "cmd": steps[0], "steps": steps, "step": 0, "time": time_limit,
           "sbatch": sbatch_opts(s, kind, purpose, time_limit) + (["--exclusive"] if "--exclusive" in opts else []),
           "after": after, "segment": 1,
           "max_segments": int(s.get("MAX_SEGMENTS", 60)), "jobs": [], "dependents": [], "status": "new",
           "smoke_skipped": skip if kind == "gpu" else None, "created": stamp,
           # the project's RL_* settings at submission: every segment runs with exactly these, so a chain resumed
           # from a shell with other settings (e.g. RL_FEWSHOT=2 left over) does not change what it measures
           "rl_env": chainlib.rl_env(os.environ)}
    path.write_text(json.dumps(doc, indent=1))
    try:
        job = submit_chain(path)
    except RuntimeError as e:
        path.unlink()
        sys.exit(str(e))
    print(f"submitted {purpose} ({kind}) as job {job}; chain {path.relative_to(ROOT)}")
    if after:
        up = chain_of_job(after)
        if up is not None:
            with chainlib.locked(up) as u:
                u["dependents"].append(job)
                latest = u["jobs"][-1]
            if latest != after:                    # the upstream chain moved on while we were submitting
                chainlib.move_dependents({"dependents": [job]}, latest)
    with open(LOGS / "submissions.jsonl", "a") as f:
        f.write(json.dumps({"time": stamp, "purpose": purpose, "kind": kind, "cmd": cmd, "job": job,
                            "after": after, "smoke_skipped": skip, "chain": path.name}) + "\n")


if __name__ == "__main__":
    main()
