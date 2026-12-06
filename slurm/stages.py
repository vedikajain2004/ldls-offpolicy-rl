#!/usr/bin/env python3
"""The GPU stages of the project, run on Param Rudra for the laptop (rudra/laptop/worker.py).

Param Rudra is GPU-only for this course (instructor, 5 Dec): the laptop samples and evaluates, Rudra trains.
The laptop reaches Rudra only through the helper (rudra/laptop/rudra.ps1), which runs rudra/gpu_stage.sh on the
login node.  Everything here is light login-node work: unpack what the laptop sent, submit GPU chains
(slurm/submit.py), read their status, pack what the laptop needs back.

    python slurm/stages.py submit <group> [sha256]   unpack inbox/<group>-in.tar (if sent), submit the group's chains
    python slurm/stages.py status [stage ...]        one @@STAGE line per stage; a finished stage is packed
                                                     (outbox/<stage>-out.tar, @@TAR line)
    python slurm/stages.py sync <async-run>          async loop: unpack chunk tars from the laptop, report LATEST/STOP
    python slurm/stages.py list                      the stages and their commands

Lines starting with @@ are for the laptop worker; everything else is for people.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "slurm"))
import chain as chainlib  # noqa: E402
import smoke as smokelib  # noqa: E402

INBOX, OUTBOX, RECORDS = ROOT / "inbox", ROOT / "outbox", ROOT / "slurm" / "stages"
PY = "python"
# replicate k (rudra/make_replicate.sh, config.py): the same stages on data sampled with other seeds; its jobs are
# named st-<stage>-rep<k> in gpu_budget.csv
REP = int((ROOT / "REPLICATE").read_text().strip()) if (ROOT / "REPLICATE").exists() else 0
SUFFIX = f"-rep{REP}" if REP else ""


def train(*a: str) -> list:
    return [PY, "-m", "rl.train", *a]


def export(run: str) -> list:
    return [PY, "scripts/export_adapter.py", "--adapter", f"{run}/adapter"]


def trained(run: str, *a: str) -> list:
    """Train one run, then convert its adapter to GGUF for the laptop's sampler (two steps)."""
    return [train(*a, "--out", run), export(run)]


R0, R1, R2 = "data/r0/rollouts.jsonl", "data/r1/rollouts.jsonl", "data/r2/rollouts.jsonl"
PB, P1, P2 = "data/r0/prepass_base.pt", "data/r1/prepass_r1.pt", "data/r2/prepass_r2.pt"
B0 = ["--rollouts", R0, "--prepass", PB]
FIGDATA = [PY, "analysis/figdata.py"]
RUN_FILES = ("adapter.gguf", "export.json", "config.json", "summary.json", "log.jsonl", "meta.json")


def run_outputs(*runs: str, peft: tuple = ()) -> list:
    out = [f"{r}/{f}" for r in runs for f in RUN_FILES]
    return out + [f"{r}/adapter" for r in peft] + [f"{r}/c5" for r in runs]


def flat(*parts) -> list:
    steps = []
    for p in parts:
        steps += p if p and isinstance(p[0], list) else [p]
    return steps


# group: submitted together (one push from the laptop); after: the stage whose chain this one waits for
STAGES = {
    # round 1 on the round-0 data: B2 first (the laptop samples round 1 with it), then the rest
    "r1": dict(group="r1", inputs=["data/r0"],
               steps=flat([PY, "-m", "rl.prepass", "--rollouts", R0, "--out", PB],
                          trained("runs/r1_pg", "--loss", "pg", *B0)),
               outputs=run_outputs("runs/r1_pg", peft=("runs/r1_pg",))),
    "r1b": dict(group="r1", after="r1",
                steps=flat(trained("runs/r1_dpo", "--loss", "dpo", *B0, "--pairs", "data/r0/pairs_tok.jsonl"),
                           trained("runs/r1_naive", "--loss", "naive", *B0),
                           trained("runs/r1_kto", "--loss", "kto", *B0), FIGDATA),
                outputs=run_outputs("runs/r1_dpo", "runs/r1_naive", "runs/r1_kto") + ["results/figdata/q1_r0.npz"]),
    # ablations and baselines on the same data (reuse prepass 1)
    "r1x": dict(group="r1", after="r1b",
                steps=flat(trained("runs/r1_pg_nostd", "--loss", "pg", "--no-std-norm", *B0),
                           trained("runs/r1_kto_pairs", "--loss", "kto", "--kto-data", "pairs",
                                   "--pairs", "data/r0/pairs_tok.jsonl", *B0),
                           trained("runs/r1_kto_signal", "--loss", "kto", "--kto-data", "signal", *B0),
                           trained("runs/r1_pg_attn", "--loss", "pg", "--targets", "q_proj", "k_proj", "v_proj",
                                   "o_proj", *B0),
                           # training seeds on the same data: replicate 0 only (replicates vary the data instead)
                           *([] if REP else trained("runs/r1_pg_s1", "--loss", "pg", "--seed", "1", *B0)
                             + trained("runs/r1_pg_s2", "--loss", "pg", "--seed", "2", *B0)
                             + trained("runs/r1_naive_s1", "--loss", "naive", "--seed", "1", *B0)
                             + trained("runs/r1_naive_s2", "--loss", "naive", "--seed", "2", *B0)),
                           [PY, "scripts/bhaskera_sft.py", "--rollouts", R0, "--out", "runs/sft_r1"],
                           export("runs/sft_r1")),
                outputs=run_outputs("runs/r1_pg_nostd", "runs/r1_kto_pairs", "runs/r1_kto_signal", "runs/r1_pg_attn",
                                    *([] if REP else ["runs/r1_pg_s1", "runs/r1_pg_s2", "runs/r1_naive_s1",
                                                      "runs/r1_naive_s2"]), "runs/sft_r1")),
    # round 2: data sampled on the laptop with B2-r1, round-0 data as stale data
    "r2": dict(group="r2", inputs=["data/r1"],
               steps=flat([PY, "-m", "rl.prepass", "--rollouts", R1, R0, "--old-adapter", "runs/r1_pg/adapter",
                           "--out", P1],
                          trained("runs/r2_pg", "--loss", "pg", "--init-adapter", "runs/r1_pg/adapter",
                                  "--rollouts", R1, "--stale", R0, "--prepass", P1)),
               outputs=run_outputs("runs/r2_pg")),
    "r2b": dict(group="r2", after="r2",
                steps=flat(trained("runs/r2_dpo", "--loss", "dpo", "--init-adapter", "runs/r1_pg/adapter",
                                   "--dpo-ref", "init", "--rollouts", R1, "--prepass", P1,
                                   "--pairs", "data/r1/pairs_tok.jsonl"),
                           trained("runs/r2_pg_nostale", "--loss", "pg", "--init-adapter", "runs/r1_pg/adapter",
                                   "--rollouts", R1, "--prepass", P1), FIGDATA),
                outputs=run_outputs("runs/r2_dpo", "runs/r2_pg_nostale")
                + ["results/figdata/stale_r0_under_r1.npz", "results/figdata/fresh_r1_under_r1.npz"]),
    "r3": dict(group="r3", inputs=["data/r2"],
               steps=flat([PY, "-m", "rl.prepass", "--rollouts", R2, R1, "--old-adapter", "runs/r2_pg/adapter",
                           "--out", P2],
                          trained("runs/r3_pg", "--loss", "pg", "--init-adapter", "runs/r2_pg/adapter",
                                  "--rollouts", R2, "--stale", R1, "--prepass", P2),
                          trained("runs/r3_dpo", "--loss", "dpo", "--init-adapter", "runs/r2_pg/adapter",
                                  "--dpo-ref", "init", "--rollouts", R2, "--prepass", P2,
                                  "--pairs", "data/r2/pairs_tok.jsonl"), FIGDATA),
               outputs=run_outputs("runs/r3_pg", "runs/r3_dpo")
               + ["results/figdata/stale_r1_under_r2.npz", "results/figdata/fresh_r2_under_r2.npz"]),
    # bonus: 3B with QLoRA (RL_MODEL=3b), round 1 on the laptop's 3B round-0 data
    "3b": dict(group="3b", inputs=["data/3b/r0"], env={"RL_MODEL": "3b"},
               requires=["models/hf/Llama-3.2-3B-Instruct/.complete"],        # bash rudra/get_3b.sh (your token)
               steps=flat([PY, "-m", "rl.prepass", "--qlora", "--rollouts", "data/3b/r0/rollouts.jsonl",
                           "--out", "data/3b/r0/prepass_base.pt"],
                          trained("runs/3b/r1_pg", "--qlora", "--loss", "pg", "--rollouts", "data/3b/r0/rollouts.jsonl",
                                  "--prepass", "data/3b/r0/prepass_base.pt"),
                          trained("runs/3b/r1_dpo", "--qlora", "--loss", "dpo", "--rollouts", "data/3b/r0/rollouts.jsonl",
                                  "--prepass", "data/3b/r0/prepass_base.pt", "--pairs", "data/3b/r0/pairs_tok.jsonl")),
               outputs=run_outputs("runs/3b/r1_pg", "runs/3b/r1_dpo", peft=("runs/3b/r1_pg",))),
    # C5, Hugging Face side on the GPU (fp32), after the laptop's llama.cpp side (runs/<run>/c5/llama<tag>.json)
    "c5": dict(group="c5", inputs=["runs/r1_pg/c5"],
               steps=[[PY, "tests/test_c5_roundtrip.py", "--adapter", "runs/r1_pg/adapter", "--stage", "hf",
                       "--dtype", "fp32", "--tag", t] for t in ("", "_q8", "_bf16")],
               outputs=["results/checks/c5_roundtrip_r1_pg.json", "results/checks/c5_roundtrip_r1_pg_q8.json",
                        "results/checks/c5_roundtrip_r1_pg_bf16.json"]),
    "c5_3b": dict(group="c5_3b", inputs=["runs/3b/r1_pg/c5"], env={"RL_MODEL": "3b"},
                  steps=[[PY, "tests/test_c5_roundtrip.py", "--adapter", "runs/3b/r1_pg/adapter", "--stage", "hf",
                          "--dtype", "fp32", "--tag", ""]],
                  outputs=["results/3b/checks/c5_roundtrip_r1_pg.json"]),
    "c5_3bq": dict(group="c5_3bq", inputs=["runs/3b/r1_pg/c5"], env={"RL_MODEL": "3b"},
                   steps=[[PY, "tests/test_c5_roundtrip.py", "--adapter", "runs/3b/r1_pg/adapter", "--stage", "hf",
                           "--dtype", "fp32", "--tag", "_q8"]],
                   outputs=["results/3b/checks/c5_roundtrip_r1_pg_q8.json"]),
    "c5_3bb": dict(group="c5_3bb", inputs=["runs/3b/r1_pg/c5"], env={"RL_MODEL": "3b"},
                   steps=[[PY, "tests/test_c5_roundtrip.py", "--adapter", "runs/3b/r1_pg/adapter", "--stage", "hf",
                           "--dtype", "fp32", "--tag", "_bf16"]],
                   outputs=["results/3b/checks/c5_roundtrip_r1_pg_bf16.json"]),
    # bonus: the asynchronous loop; the laptop samples, chunks come in through `sync`, each version is exported
    "async2": dict(group="async2", async_root="data/async2",
                   steps=[[PY, "-m", "rl.async_train", "--root", "data/async2", "--steps", "auto",
                           "--target-versions", "12", "--export-gguf"]],
                   outputs=["data/async2/log.jsonl", "data/async2/trainer_state.json", "data/async2/policies/*/meta.json"]),
    "async": dict(group="async", async_root="data/async",
                  steps=[[PY, "-m", "rl.async_train", "--root", "data/async", "--target-versions", "12",
                          "--export-gguf"]],
                  outputs=["data/async/log.jsonl", "data/async/trainer_state.json", "data/async/policies/*/meta.json"]),
}


def say(*a) -> None:
    print("@@" + " ".join(str(x) for x in a), flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def safe_extract(tar_path: Path, dest: Path, allowed: list, pattern: str | None = None) -> list:
    """Extract only regular files and folders under the allowed prefixes (the laptop sends data, never code)."""
    names = []
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            n = os.path.normpath(m.name)
            ok = any(n == a or n.startswith(a.rstrip("/") + "/") for a in allowed) if pattern is None \
                else re.fullmatch(pattern, n) is not None
            if n.startswith("..") or os.path.isabs(n) or not (m.isfile() or m.isdir()) or not ok:
                raise SystemExit(f"refusing {m.name} in {tar_path.name}")
        t.extractall(dest, filter="data")
        names = [m.name for m in t.getmembers() if m.isfile()]
    return names


def record(stage: str) -> dict | None:
    f = RECORDS / f"{stage}.json"
    return json.loads(f.read_text()) if f.exists() else None


def chain_doc(stage: str) -> dict | None:
    r = record(stage)
    if not r or not (ROOT / r["chain"]).exists():
        return None
    return chainlib.load(ROOT / r["chain"])


def state_of(stage: str) -> tuple:
    d = chain_doc(stage)
    if d is None:
        return "MISSING", ""
    st, job = d["status"], d["jobs"][-1] if d["jobs"] else "-"
    if st == "done":
        return "DONE", job
    if st in ("failed", "stopped", "cancelled"):
        return "FAILED", f"{st} job {job}"
    if st == "needs-resume":
        return "RESUME", job
    if st == "running":
        return "RUNNING", f"job {job} step {d.get('step', 0) + 1}/{len(chainlib.steps(d))}"
    return "QUEUED", f"job {job}"


def submit_stage(stage: str) -> None:
    spec = STAGES[stage]
    st, info = state_of(stage)
    if st in ("DONE", "RUNNING", "QUEUED"):
        say("STAGE", stage, st, info, "(already submitted)")
        return
    after = None
    if spec.get("after"):
        ast, _ = state_of(spec["after"])
        if ast == "FAILED" or ast == "MISSING":
            say("STAGE", stage, "BLOCKED", f"{spec['after']} is {ast}")
            return
        if ast != "DONE":
            after = chain_doc(spec["after"])["jobs"][-1]
    # project brief: no job is submitted before its CPU smoke test passes (run on the laptop: slurm/smoke.py)
    rec = str(smokelib.record_path(stage).relative_to(ROOT))
    try:
        smokelib.verify(rec, spec["steps"], spec.get("env", {}).get("RL_MODEL", "1b"))
    except SystemExit as e:
        say("STAGE", stage, "FAILED", f"not submitted: {e}")
        return
    cmd = [PY, "slurm/submit.py", f"st-{stage}{SUFFIX}", "--smoke-record", rec] + (["--after", after] if after else [])
    cmd += ["--"]
    for i, s in enumerate(spec["steps"]):
        cmd += ([":::"] if i else []) + s
    env = {**os.environ, **spec.get("env", {})}
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print(r.stdout + r.stderr, end="")
    m = re.search(r"chain (slurm/chains/\S+\.json)", r.stdout)
    if r.returncode != 0 or not m:
        say("STAGE", stage, "FAILED", "submission failed")
        return
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / f"{stage}.json").write_text(json.dumps({"stage": stage, "chain": m.group(1),
                                                        "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    say("STAGE", stage, "QUEUED", m.group(1))


def cmd_submit(group: str, want_sha: str | None) -> None:
    stages = [s for s, v in STAGES.items() if v["group"] == group]
    if not stages:
        raise SystemExit(f"unknown group {group}")
    tar = INBOX / f"{group}-in.tar"
    passed = [str(smokelib.record_path(s).relative_to(ROOT)) for s in stages]   # the laptop's smoke-test passes
    if tar.exists():
        if want_sha and sha256(tar) != want_sha:
            raise SystemExit(f"{tar.name}: sha256 differs from what the laptop sent; send it again")
        allowed = sorted({a for s in stages for a in STAGES[s].get("inputs", [])}) + passed
        n = safe_extract(tar, ROOT, allowed)
        tar.unlink()
        print(f"unpacked {len(n)} files from {tar.name}")
    st_tar = INBOX / f"{group}-smoke.tar"                  # async stages: the records come on their own
    if st_tar.exists():
        n = safe_extract(st_tar, ROOT, passed)
        st_tar.unlink()
        print(f"unpacked {len(n)} smoke-test records from {st_tar.name}")
    for s in stages:
        for need in STAGES[s].get("inputs", []) + STAGES[s].get("requires", []):
            if not (ROOT / need).exists():
                say("STAGE", s, "FAILED", f"input {need} missing")
                return
        submit_stage(s)


def pack(stage: str) -> None:
    out = OUTBOX / f"{stage}-out.tar"
    if out.exists():
        say("TAR", stage, out.relative_to(ROOT), out.stat().st_size, sha256(out))
        return
    files = []
    for g in STAGES[stage]["outputs"]:
        p = ROOT / g
        if "*" in g:
            files += [x for x in ROOT.glob(g) if x.is_file()]
        elif p.is_dir():
            files += [x for x in p.rglob("*") if x.is_file() and x.suffix not in (".pt",) and "checkpoint" not in x.name]
        elif p.exists():
            files.append(p)
    d = chain_doc(stage)
    if d:
        files.append(ROOT / record(stage)["chain"])
        files += [p for j in d["jobs"] for p in (ROOT / "slurm" / "logs").glob(f"*.{j}.out")]
    OUTBOX.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as t:
        for f in sorted(set(files)):
            t.add(f, arcname=str(f.relative_to(ROOT)))
    tmp.replace(out)
    say("TAR", stage, out.relative_to(ROOT), out.stat().st_size, sha256(out))


def log_tail(stage: str, n: int = 25) -> None:
    d = chain_doc(stage)
    if not d or not d["jobs"]:
        return
    logs = sorted((ROOT / "slurm" / "logs").glob(f"*.{d['jobs'][-1]}.out"))
    if logs:
        for ln in logs[-1].read_text(errors="replace").splitlines()[-n:]:
            print("    | " + ln)


def cmd_status(stages: list) -> None:
    try:                                  # GPU chains whose job vanished (node failure) continue by themselves
        sys.path.insert(0, str(ROOT / "slurm"))
        import submit  # noqa: E402
        submit.heal()
    except Exception as e:  # noqa: BLE001
        print(f"(heal skipped: {e})")
    for s in stages or [s for s in STAGES if record(s)]:
        st, info = state_of(s)
        if st == "RESUME":                 # the next segment could not be submitted from the compute node
            r = subprocess.run([PY, "slurm/submit.py", "--resume", record(s)["chain"]], cwd=ROOT,
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            print(r.stdout + r.stderr, end="")
            st, info = state_of(s)
        say("STAGE", s, st, info)
        if st == "DONE":
            pack(s)
        elif st == "FAILED":
            log_tail(s)


def cmd_sync(name: str) -> None:
    root = ROOT / STAGES[name]["async_root"]
    (root / "rollouts").mkdir(parents=True, exist_ok=True)
    (root / "policies").mkdir(parents=True, exist_ok=True)
    n = 0
    for tar in sorted(INBOX.glob(f"{name}-chunk-*.tar")):
        safe_extract(tar, root / "rollouts", [], pattern=r"chunk_L\d+_\d+\.[a-z.]+")
        tar.unlink()
        n += 1
    lp = root / "policies" / "LATEST"
    k = int(lp.read_text().strip()) if lp.exists() else 0
    st, info = state_of(name)
    say("SYNC", name, "chunks_in", n, "chunks_total", len(list((root / "rollouts").glob("*.sampler.json"))))
    say("LATEST", name, k, "gguf" if (root / "policies" / f"v{k}" / "adapter.gguf").exists() else "no-gguf")
    say("STOP", name, int((root / "STOP").exists()))
    say("STAGE", name, st, info)
    if st == "FAILED":
        log_tail(name)


def main() -> None:
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "list":
        for s, v in STAGES.items():
            print(f"{s} (group {v['group']}{', after ' + v['after'] if v.get('after') else ''}):")
            for st in v["steps"]:
                print("   ", shlex.join(st))
    elif a[0] == "submit":
        cmd_submit(a[1], a[2] if len(a) > 2 and a[2] != "-" else None)
    elif a[0] == "status":
        cmd_status(a[1:])
    elif a[0] == "sync":
        cmd_sync(a[1])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
