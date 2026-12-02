#!/usr/bin/env python3
"""A tiny stand-in for SLURM, to test job chains (slurm/job.sbatch, chain.py, submit.py) without a cluster.

Jobs live in $FAKE_SLURM_DIR/jobs/<id>.json.  `fake_slurm.py scheduler` starts pending jobs whose dependency
is met, sends the batch shell USR1 FAKE_SIGNAL_LEAD_S before the (scaled) time limit FAKE_LIMIT_S, and kills
jobs at the limit, like SLURM.  sbatch / squeue / scontrol / srun in bin/ call into this file.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

D = Path(os.environ["FAKE_SLURM_DIR"])
J = D / "jobs"
LIMIT = float(os.environ.get("FAKE_LIMIT_S", "120"))
LEAD = float(os.environ.get("FAKE_SIGNAL_LEAD_S", "40"))
DONE = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL")


def jobs() -> list:
    return [json.loads(p.read_text()) for p in sorted(J.glob("*.json"), key=lambda p: int(p.stem))]


def save(j: dict) -> None:
    tmp = J / f"{j['id']}.tmp"
    tmp.write_text(json.dumps(j))
    tmp.replace(J / f"{j['id']}.json")


def get(i: str) -> dict | None:
    p = J / f"{i}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _secs(t: str) -> int:
    p = [int(x) for x in t.split(":")] if t and "-" not in t else []
    return {3: lambda: p[0] * 3600 + p[1] * 60 + p[2], 2: lambda: p[0] * 60 + p[1], 1: lambda: p[0] * 60}.get(len(p), lambda: 0)()


def sbatch(argv: list) -> None:
    J.mkdir(parents=True, exist_ok=True)
    opts, rest = {}, []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and not rest:
            k, _, v = a[2:].partition("=")
            opts[k] = v
        else:
            rest.append(a)
        i += 1
    script, args = rest[0], rest[1:]
    for line in Path(script).read_text().splitlines():           # #SBATCH lines, command line wins
        m = re.match(r"#SBATCH\s+--([\w-]+)=?(\S*)", line)
        if m and m.group(1) not in opts:
            opts[m.group(1)] = m.group(2)
    jid = str(1000 + len(list(J.glob("*.json"))))
    dep = opts.get("dependency", "")
    j = {"id": jid, "name": opts.get("job-name", "job"), "script": script, "args": args, "cwd": os.getcwd(),
         "env": dict(os.environ), "dependency": dep.split(":", 1)[1] if dep.startswith("afterok:") else None,
         "output": opts.get("output", "slurm-%j.out"), "state": "PENDING", "cpus": opts.get("cpus-per-task", "1"),
         "limit": min(LIMIT, _secs(opts.get("time", "")) or LIMIT)}
    save(j)
    print(jid)


def scheduler() -> None:
    procs = {}
    while not (D / "STOP").exists():
        for j in jobs():
            if j["state"] == "PENDING":
                dep = get(j["dependency"]) if j["dependency"] else None
                if j["dependency"] and (dep is None or dep["state"] != "COMPLETED"):
                    if dep is not None and dep["state"] in DONE and j.get("reason") != "DependencyNeverSatisfied":
                        j["reason"] = "DependencyNeverSatisfied"
                        save(j)
                    continue
                out = Path(j["cwd"]) / j["output"].replace("%x", j["name"]).replace("%j", j["id"])
                out.parent.mkdir(parents=True, exist_ok=True)
                env = {**j["env"], "SLURM_JOB_ID": j["id"], "SLURM_SUBMIT_DIR": j["cwd"],
                       "SLURM_CPUS_PER_TASK": j["cpus"], "SLURMD_NODENAME": "fakenode",
                       "SLURM_RESTART_COUNT": str(j.get("restarts", 0))}
                p = subprocess.Popen(["bash", j["script"], *j["args"]], cwd=j["cwd"], env=env,
                                     stdout=open(out, "a"), stderr=subprocess.STDOUT, start_new_session=True)
                procs[j["id"]] = p
                j.update(state="RUNNING", start=time.time(), pid=p.pid, signalled=False)
                save(j)
            elif j["state"] == "RUNNING" and (D / f"fail-{j['id']}").exists():
                mark = json.loads((D / f"fail-{j['id']}").read_text())
                (D / f"fail-{j['id']}").unlink()
                try:
                    procs[j["id"]].wait(timeout=5)
                except Exception:
                    pass
                j.update(mark)
                save(j)
            elif j["state"] == "RUNNING":
                p = procs[j["id"]]
                el = time.time() - j["start"]
                rc = p.poll()
                if rc is not None:
                    j.update(state="COMPLETED" if rc == 0 else "FAILED", rc=rc, end=time.time())
                    save(j)
                elif el >= j.get("limit", LIMIT):
                    os.killpg(p.pid, signal.SIGTERM)
                    time.sleep(3)
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
                    j.update(state="TIMEOUT", rc=p.returncode, end=time.time())
                    save(j)
                elif el >= j.get("limit", LIMIT) - LEAD and not j["signalled"]:
                    os.kill(p.pid, signal.SIGUSR1)                   # B: only the batch shell
                    j["signalled"] = True
                    save(j)
        time.sleep(0.3)


def squeue(argv: list) -> None:
    fmt = argv[argv.index("-o") + 1] if "-o" in argv else "%i %T"
    only = argv[argv.index("-j") + 1] if "-j" in argv else None
    for j in jobs():
        if j["state"] in DONE or (only and j["id"] != only):
            continue
        el = time.time() - j.get("start", time.time())
        left = int(j.get("limit", LIMIT) - el) if j["state"] == "RUNNING" else int(j.get("limit", LIMIT))
        vals = {"%i": j["id"], "%T": j["state"], "%M": f"{int(el) // 60}:{int(el) % 60:02d}",
                "%L": f"{left // 60}:{left % 60:02d}", "%R": j.get("reason", "")}
        print(re.sub(r"%[iTMLR]", lambda m: vals[m.group(0)], fmt))


def sacct(argv: list) -> None:
    j = get(argv[argv.index("-j") + 1])
    if j is None:
        return
    el = int(j.get("end", time.time()) - j.get("start", time.time())) if j.get("start") else 0
    print(f"{j['state']}|{el}")


def sinfo(argv: list) -> None:
    lim = int(os.environ.get("FAKE_PARTITION_MAX_S", "0"))
    print(f"{lim // 60}:{lim % 60:02d}" if lim else "infinite")


def fail(argv: list) -> None:
    """Simulate a node failure for job argv[0]: kill it without warning; argv[1] == 'requeue' requeues it."""
    j = get(argv[0])
    mark = {"state": "PENDING", "restarts": j.get("restarts", 0) + 1} if argv[1:] == ["requeue"] else \
           {"state": "NODE_FAIL", "end": time.time()}
    (D / f"fail-{j['id']}").write_text(json.dumps(mark))        # before the kill: the scheduler must see it
    os.killpg(j["pid"], signal.SIGKILL)


def scontrol(argv: list) -> None:
    kv = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    j = get(kv["JobId"])
    if j is None or j["state"] != "PENDING":
        sys.exit("scontrol: job not pending")
    dep = kv.get("Dependency", "")
    j["dependency"] = dep.split(":", 1)[1] if dep.startswith("afterok:") else None
    j.pop("reason", None)
    save(j)


def srun(argv: list) -> None:
    i = 0
    while i < len(argv) and argv[i].startswith("-"):
        i += 1
    os.execvp(argv[i], argv[i:])


if __name__ == "__main__":
    {"sbatch": sbatch, "squeue": squeue, "scontrol": scontrol, "srun": srun, "sacct": sacct, "sinfo": sinfo,
     "fail": fail,
     "scheduler": lambda _a: scheduler()}[sys.argv[1]](sys.argv[2:])
