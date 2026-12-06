#!/usr/bin/env python3
"""Laptop worker: every CPU part of the project on the laptop, every GPU part on Param Rudra.

The course allows only GPU jobs on Param Rudra (instructor, 5 Dec), so this laptop samples every round,
evaluates every model and runs the CPU checks, while Rudra only trains.  rudra/laptop/run_laptop.sh sets up
~/ldls-laptop (repository, Python, llama.cpp, model files) and starts this worker; it then works through
the plan below by itself, in dependency order, two sampler processes at a time (8 threads each).

Rudra is reached only through the helper window (rudra.ps1) that is already running on Windows: the worker
writes helper files into ldls\\rudra\\queue (push a tar of rollouts, run `bash rudra/gpu_stage.sh ...` on the
login node, pull a tar of trained adapters) and reads the results from ldls\\rudra\\out and ldls\\rudra\\down.
Nothing from Rudra is ever executed here: what comes back is data (adapters, logs), unpacked into the repository.

Replicates (README: replicates): the same pipeline again from training data sampled with other seeds, in
~/ldls-laptop/rl-rep<k> here and group_1/rl-rep<k> on Rudra (rudra/make_replicate.sh); task names start with rep<k>.

Progress, for people (and Claude): ldls\\laptop-run\\status.json, worker.log and logs\\<task>.log.
    RETRY:  create ldls\\laptop-run\\retry\\<task>    (empty file) to run a failed (or done) task again
    STOP:   Ctrl+C.  Sampler processes already running keep going and are picked up again on the next start.
With UPDATE=1 (the default) the worker pulls the repository every 10 minutes, so fixes pushed to GitHub reach
tasks that start later; the worker restarts itself when this file changes.  UPDATE=0 turns that off.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = REPO.parent
LDLS = Path(os.environ.get("LDLS", "/mnt/c/Users/jain2/Documents/ldls"))
H = LDLS / "rudra"
QUEUE, OUT, UP, DOWN = H / "queue", H / "out", H / "up", H / "down"
RUN = LDLS / "laptop-run"
STATE, LOGS = W / "state", W / "logs"
GROUP = "/scratch/ldls-iiitd/ldls2026/group_1"
REMOTE = f"{GROUP}/rl-final"
# replicates of the whole pipeline (rudra/make_replicate.sh, config.py): ~/ldls-laptop/rl-rep<k> here and
# group_1/rl-rep<k> on Rudra, same tasks on data sampled with other seeds; REPLICATES="" turns them off
REPS = [int(k) for k in os.environ.get("REPLICATES", "1 2").split()]
SLOTS = int(os.environ.get("SLOTS", "2"))          # sampler processes at once (memory: ~2 GB each for 1B)
THREADS = int(os.environ.get("THREADS", "8"))      # llama.cpp threads per process
POLL_S = int(os.environ.get("WORKER_POLL_S", "150"))   # GPU stage status check (one ssh through the helper)
SYNC_S = int(os.environ.get("WORKER_SYNC_S", "25"))    # async loop: how often to ask for the newest policy
UPDATE = os.environ.get("UPDATE", "1") == "1"
PY = "python"
SELF_MTIME = Path(__file__).stat().st_mtime
LIMIT = int(os.environ.get("WORKER_TEST_LIMIT", "0"))   # tests only: a few tasks per sampling/evaluation command
TINY = os.environ.get("RL_TINY") == "1"                  # tests only: the tiny model (names follow config.py)
TAG = "tiny" if TINY else "Llama-3.2-1B-Instruct"
HF1 = "models/tiny-hf" if TINY else f"models/hf/{TAG}"
Q4 = f"models/{'tiny' if TINY else 'gguf'}/{TAG}-Q4_K_M.gguf"
BI1 = "artifacts/models/BUILD_INFO-Llama-3.2-1B-Instruct.json"
RES = "results/tiny" if TINY else "results"


# ------------------------------------------------------------------------------------------------ the plan
def group_stages(group: str) -> list:
    """The stages slurm/stages.py submits for a group (a GPU group, or an async run), in order."""
    sys.path.insert(0, str(REPO / "slurm"))
    import stages as stagelib                    # noqa: E402 - the same definitions Rudra uses
    return [s for s, v in stagelib.STAGES.items() if v["group"] == group]


# the project brief: "No job is submitted before its CPU smoke test passes: the same script, run on 2 batches with a
# tiny model or --dry-run".  Param Rudra is GPU-only and its login node runs no compute, so the smoke test runs here
# (slurm/smoke.py), and its pass goes to Rudra with the stage's inputs; stages.py and submit.py refuse a job without
# one.  The packages the dry runs import, as on Rudra (peft, bitsandbytes for the 3B QLoRA, Bhaskera 3.0's config and
# model loader; Bhaskera without its GPU-only extras)
BHASKERA_GIT = "git+https://github.com/dcll-iiitd/Bhaskera@3e2af08"
SMOKE_ENV = (f"{PY} -m pip install -q peft==0.22.0 accelerate pyyaml omegaconf bitsandbytes==0.48.2 && "
             f"{PY} -m pip install -q --no-deps \"bhaskera @ {BHASKERA_GIT}\" && "
             f"{PY} -c \"import peft, bhaskera.config; print('peft', peft.__version__); "
             "from rl.policy import bhaskera_available as b; print('Bhaskera model loader:', b())\" && "
             "mkdir -p slurm/smoke && date -u > slurm/smoke/env.ok")


def add_smoke(T: list) -> list:
    """A smoke:<group> task before every GPU submission (gpu:<group>) and every async trainer (async run)."""
    out = []
    for t in T:
        if t["kind"] in ("gpu", "async"):
            group = t["group"] if t["kind"] == "gpu" else t["run"]
            stages = group_stages(group)
            base = f"gpu:{group}" if t["kind"] == "gpu" else group
            ns = t["name"][:-len(base)] if t["name"].endswith(base) else ""      # 'rep1.' for replicate 1
            sm = dict(name=f"{ns}smoke:{group}", kind="local", slots=1, prio=t["prio"],
                      deps=list(t.get("deps", [])) + ["smoke-env"],
                      cmd=f"{PY} slurm/smoke.py run {' '.join(stages)}",
                      check=f"slurm/smoke/passed/{stages[-1]}.json", stages=stages)
            for k in ("root", "remote", "lab"):
                if k in t:
                    sm[k] = t[k]
            t["deps"] = list(t.get("deps", [])) + [sm["name"]]
            t["smoke_stages"] = stages
            out.append(sm)
        out.append(t)
    return out


def troot(t: dict) -> Path:
    """The folder a task runs in and whose files it reads and writes (a replicate's clone, or the repository)."""
    return Path(t["root"]) if t.get("root") else REPO


def tremote(t: dict) -> str:
    return t.get("remote", REMOTE)


def tlab(t: dict) -> str:
    """Prefix for helper file names and stage keys: '' for the main run, 'rep1-' for replicate 1."""
    return t.get("lab", "")


def ev(name: str, lora: str | None, deps: list, prio: int, env: dict | None = None, slots: int = 1) -> dict:
    cmd = f"{PY} eval/evaluate.py --name {name}" + (f" --lora {lora}" if lora else "") + (f" --limit {LIMIT}" if LIMIT else "")
    return dict(name=f"eval:{name}", kind="local", cmd=cmd, deps=deps, prio=prio, env=env or {}, slots=slots,
                check=f"{RES}/{'3b/' if (env or {}).get('RL_MODEL') == '3b' else ''}eval/{name}.json")


def sample_round(name: str, rnd: int, out: str, lora: str | None, deps: list, prio: int, env: dict | None = None,
                 parallel: int = 2) -> dict:
    lo = (f" --lora {lora}" if lora else "") + (f" --limit {LIMIT}" if LIMIT else "")
    cmd = (f"{PY} scripts/sample_shards.py --parallel {parallel} --threads-total {THREADS * SLOTS} --split train "
           f"--round {rnd} --grammar{lo} --out {out}/rollouts.jsonl && "
           f"{PY} scripts/calibrate_round.py --rollouts {out}/rollouts.jsonl --outdir {out}")
    return dict(name=name, kind="local", cmd=cmd, deps=deps, prio=prio, env=env or {}, slots=SLOTS,
                check=f"{out}/pairs_tok.jsonl")


def c5_llama(run: str, tag: str, base: str | None, deps: list, prio: int, env: dict | None = None) -> dict:
    b = f" --base-gguf {base}" if base else ""
    cmd = (f"{PY} tests/test_c5_roundtrip.py --adapter {run}/adapter --gguf-adapter {run}/adapter.gguf "
           f"--stage llama{b} --tag '{tag}'")
    return dict(name=f"c5llama:{run.split('/')[-1]}{tag}{'-3b' if env else ''}", kind="local", cmd=cmd, deps=deps,
                prio=prio, env=env or {}, slots=SLOTS if env else 1, check=f"{run}/c5/llama{tag}.json")


B3 = {"RL_MODEL": "3b"}
GL = "models/gguf-laptop"


def plan() -> list:
    T = []
    # models: the HF weights (pulled by Claude through the helper) -> BF16, Q4_K_M (sha256 checked against the
    # GGUF in use) and Q8_0, all built here
    # (either copied from Rudra by the helper, or downloaded here by rudra/get_3b.sh); sha256 checked against HF
    T.append(dict(name="hf1b", kind="local", gate=f"pull-hf1b|file:{HF1}/.complete", prio=5, slots=0,
                  cmd=f"if [ ! -f {HF1}/.complete ]; then "
                      "d=$(ls -d \"$LDLS\"/rudra/down/*-pull-hf1b/Llama-3.2-1B-Instruct | tail -1) && "
                      f"mkdir -p {HF1} && cp -f \"$d\"/* {HF1}/; fi && ls -la {HF1} && "
                      f"{PY} rudra/laptop/check_hf.py {HF1}",
                  check=f"{HF1}/model.safetensors"))
    T.append(dict(name="gguf-laptop", kind="local", deps=["hf1b"], prio=40, slots=SLOTS,
                  cmd=f"RL_GGUF_DIR={GL} {PY} scripts/build_gguf.py --keep-bf16 && "
                      f"RL_GGUF_DIR={GL} {PY} scripts/build_gguf.py --quant Q8_0 --stage quantize --keep-bf16 && "
                      f"{PY} rudra/laptop/compare_gguf.py {GL}/{TAG}-Q4_K_M.gguf --ref {Q4} --build-info {BI1} && "
                      f"{PY} rudra/laptop/compare_gguf.py {GL}/{TAG}-BF16.gguf --key gguf_bf16_sha256 --build-info {BI1}",
                  check=f"{GL}/{TAG}-Q8_0.gguf"))
    # ---- critical path: round 0 -> GPU round 1 -> round-1 sampling with B2-r1 -> round 2 -> round 3
    T.append(sample_round("r0", 0, "data/r0", None, [], 1))
    T.append(dict(name="gpu:r1", kind="gpu", group="r1", inputs=["data/r0"], deps=["r0"], prio=1))
    for s in ("r1", "r1b", "r1x"):
        T.append(dict(name=f"pull:{s}", kind="pull", stage=s, deps=["gpu:r1"], prio=1))
    T.append(sample_round("r1s", 1, "data/r1", "runs/r1_pg/adapter.gguf", ["pull:r1"], 2))
    T.append(dict(name="gpu:r2", kind="gpu", group="r2", inputs=["data/r1"], deps=["r1s"], prio=2))
    for s in ("r2", "r2b"):
        T.append(dict(name=f"pull:{s}", kind="pull", stage=s, deps=["gpu:r2"], prio=2))
    T.append(sample_round("r2s", 2, "data/r2", "runs/r2_pg/adapter.gguf", ["pull:r2"], 3))
    T.append(dict(name="gpu:r3", kind="gpu", group="r3", inputs=["data/r2"], deps=["r2s"], prio=3))
    T.append(dict(name="pull:r3", kind="pull", stage="r3", deps=["gpu:r3"], prio=3))
    # ---- held-out evaluation (40 tasks x 16, same seed for every model)
    T.append(ev("base", None, [], 8))
    for n, run, dep in (("pg-r1", "r1_pg", "pull:r1"), ("dpo-r1", "r1_dpo", "pull:r1b"),
                        ("naive-r1", "r1_naive", "pull:r1b"), ("kto-r1", "r1_kto", "pull:r1b"),
                        ("pg-r2", "r2_pg", "pull:r2"), ("dpo-r2", "r2_dpo", "pull:r2b"),
                        ("pg-r2-nostale", "r2_pg_nostale", "pull:r2b"),
                        ("pg-r3", "r3_pg", "pull:r3"), ("dpo-r3", "r3_dpo", "pull:r3")):
        T.append(ev(n, f"runs/{run}/adapter.gguf", [dep], 8 if n != "kto-r1" else 15))
    for n, run in (("pgnostd-r1", "r1_pg_nostd"), ("kto-pairs-r1", "r1_kto_pairs"), ("kto-signal-r1", "r1_kto_signal"),
                   ("pg-r1-attn", "r1_pg_attn"), ("pg-r1-s1", "r1_pg_s1"), ("pg-r1-s2", "r1_pg_s2"),
                   ("naive-r1-s1", "r1_naive_s1"), ("naive-r1-s2", "r1_naive_s2"), ("sft-r1", "sft_r1")):
        T.append(ev(n, f"runs/{run}/adapter.gguf", ["pull:r1x"], 20))
    # ---- checks: C1 on the laptop (8 threads; the replay again with 1 and 16 threads), C5 llama.cpp side here and
    # the Hugging Face side on the GPU
    T.append(dict(name="c1", kind="local", prio=9, slots=1, deps=[],
                  cmd=f"{PY} scripts/sample.py --split train --limit 20 --grammar --out data/c1/rollouts.jsonl && "
                      f"{PY} tests/test_c1_behavior_logprobs.py --rollouts data/c1/rollouts.jsonl && "
                      "for t in 1 16; do mkdir -p data/c1_t$t && cp data/c1/rollouts.* data/c1_t$t/ && "
                      f"RL_THREADS=$t {PY} tests/test_c1_behavior_logprobs.py --rollouts data/c1_t$t/rollouts.jsonl; done",
                  check=f"{RES}/checks/c1_behavior_logprobs_c1.json"))
    T.append(c5_llama("runs/r1_pg", "", None, ["pull:r1"], 9))
    T.append(c5_llama("runs/r1_pg", "_q8", f"{GL}/{TAG}-Q8_0.gguf", ["pull:r1", "gguf-laptop", "c5llama:r1_pg"], 9))
    # one at a time: every C5 run of an adapter shares its scratch files in runs/<run>/c5/
    T.append(c5_llama("runs/r1_pg", "_bf16", f"{GL}/{TAG}-BF16.gguf", ["pull:r1", "gguf-laptop", "c5llama:r1_pg_q8"], 9))
    T.append(dict(name="gpu:c5", kind="gpu", group="c5", inputs=["runs/r1_pg/c5"], prio=9,
                  deps=["c5llama:r1_pg", "c5llama:r1_pg_q8", "c5llama:r1_pg_bf16"]))
    T.append(dict(name="pull:c5", kind="pull", stage="c5", deps=["gpu:c5"], prio=9))
    # ---- bonus: asynchronous loop (laptop sampler, Rudra trainer), run 2 (B2 budget tied to new data) and run 1
    T.append(dict(name="async2", kind="async", run="async2", chunk_tasks=16, deps=["r2s"], prio=12))
    T.append(ev("async2-v12", "data/async2/policies/v12/adapter.gguf", ["async2"], 21))
    T.append(dict(name="async", kind="async", run="async", chunk_tasks=8, deps=["async2"], prio=14))
    T.append(ev("async-v12", "data/async/policies/v12/adapter.gguf", ["async"], 21))
    # ---- bonus: 3B (QLoRA on Rudra); waits for the 3B download on the laptop (rudra/get_3b.sh, your token)
    T.append(dict(name="3b-model", kind="local", gate="file:models/hf/Llama-3.2-3B-Instruct/.complete", prio=13,
                  slots=SLOTS, cmd=f"RL_MODEL=3b {PY} scripts/build_gguf.py && "
                      f"{PY} rudra/laptop/compare_gguf.py models/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf "
                      "--build-info artifacts/models/BUILD_INFO-Llama-3.2-3B-Instruct.json",
                  check="models/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf"))
    T.append(sample_round("3b-r0", 0, "data/3b/r0", None, ["3b-model", "r2s"], 13, env=B3, parallel=1))
    T.append(dict(name="gpu:3b", kind="gpu", group="3b", inputs=["data/3b/r0"], deps=["3b-r0"], prio=13))
    T.append(dict(name="pull:3b", kind="pull", stage="3b", deps=["gpu:3b"], prio=13))
    T.append(ev("base", None, ["3b-model", "3b-r0"], 22, env=B3, slots=SLOTS) | {"name": "eval:3b-base"})
    T.append(ev("pg-r1", "runs/3b/r1_pg/adapter.gguf", ["pull:3b"], 22, env=B3, slots=SLOTS) | {"name": "eval:3b-pg-r1"})
    T.append(ev("dpo-r1", "runs/3b/r1_dpo/adapter.gguf", ["pull:3b"], 22, env=B3, slots=SLOTS) | {"name": "eval:3b-dpo-r1"})
    T.append(c5_llama("runs/3b/r1_pg", "", None, ["pull:3b"], 22, env=B3))
    T.append(dict(name="gpu:c5_3b", kind="gpu", group="c5_3b", inputs=["runs/3b/r1_pg/c5"], prio=22,
                  deps=["c5llama:r1_pg-3b"]))
    T.append(dict(name="pull:c5_3b", kind="pull", stage="c5_3b", deps=["gpu:c5_3b"], prio=22))
    # ---- calibration: the two-shot prompt the brief suggests (kept for the comparison table); repeatability
    T.append(sample_round("r0-twoshot", 0, "data/r0-twoshot", None, ["r2s"], 30, env={"RL_FEWSHOT": "2"}))
    T.append(ev("base-twoshot", None, ["r0-twoshot"], 30, env={"RL_FEWSHOT": "2"}))
    for n, lora, dep in (("base-repro", None, "eval:base"), ("pg-r1-repro", "runs/r1_pg/adapter.gguf", "eval:pg-r1"),
                         ("dpo-r1-repro", "runs/r1_dpo/adapter.gguf", "eval:dpo-r1"),
                         ("naive-r1-repro", "runs/r1_naive/adapter.gguf", "eval:naive-r1"),
                         ("pg-r2-repro", "runs/r2_pg/adapter.gguf", "eval:pg-r2"),
                         ("dpo-r2-repro", "runs/r2_dpo/adapter.gguf", "eval:dpo-r2")):
        T.append(ev(n, lora, [dep], 35))
    # ---- quiet-machine measurements last: Part A again (its completions feed the engine-accuracy check), the G
    # sweep, STREAM; then the checks that load the HF model in fp32 (about 5 GB) one at a time
    every_eval = [t["name"] for t in T if t["name"].startswith("eval:") and not t["name"].startswith("eval:3b")]
    quiet = ["r2s", "pull:r3", "async"] + every_eval      # local tasks never share the machine with it (slots)
    T.append(dict(name="partA", kind="local", prio=50, slots=SLOTS, deps=quiet,
                  cmd=f"RL_THREADS=8 {PY} scripts/bench_sampler.py --limit 10 --reps 3 && bash scripts/bench_stream.sh",
                  check=f"{RES}/bench_sampler.csv"))
    T.append(dict(name="gsweep", kind="local", prio=51, slots=SLOTS, deps=["partA"],
                  cmd=f"RL_THREADS=8 {PY} scripts/bench_sampler.py --limit 8 --reps 3 --g-sweep 1 2 4 8 16",
                  check=f"{RES}/bench_gsweep.csv"))
    T.append(dict(name="accuracy", kind="local", prio=52, slots=SLOTS, deps=["partA", "hf1b"],
                  cmd=f"{PY} scripts/engine_accuracy.py data/bench/naive_L10_N384_rep0.jsonl "
                      "data/bench/A1_L10_N384_rep0.jsonl data/bench/A1_f16-KV_FA_L10_N384_rep0.jsonl",
                  check=f"{RES}/checks/engine_accuracy.json"))
    T.append(dict(name="day1", kind="local", prio=53, slots=SLOTS, deps=["hf1b", "accuracy"],
                  cmd=f"{PY} scripts/check_day1.py", check=f"{RES}/checks/day1.json"))
    T.append(dict(name="figdata", kind="local", prio=54, slots=0, deps=["async", "async2"],
                  cmd=f"{PY} analysis/figdata.py && {PY} eval/evaluate.py --table && RL_MODEL=3b {PY} eval/evaluate.py --table"))
    # ---- everything else the first run had: C1 diagnostics (each variant sampled with its own setting, since the
    # replay uses the setting the rollouts were sampled with), 3B C5 on Q8_0 / BF16 bases, 3B day-1, 3B log-ratios,
    # the sha256 manifest
    for v in ("nolf", "avx2"):
        T.append(dict(name=f"build-{v}", kind="local", prio=60, slots=SLOTS, cmd=f"{PY} scripts/build_variant.py {v}",
                      check=f"third_party/llama.cpp/build-{v}/bin/llama-rl-sampler"))
    for nm, extra, slots, deps in (("c1_t1", " --threads 1", 1, []), ("c1_t16", " --threads 16", SLOTS, []),
                                   ("c1_t28", " --threads 28", SLOTS, []), ("c1_unified", " --kv-unified", 1, []),
                                   ("c1_norepack", " --no-repack", 1, []), ("c1_nogram", "", 1, []),
                                   ("c1_nolf", "", 1, ["build-nolf"]), ("c1_avx2", "", 1, ["build-avx2"])):
        gram = "" if nm == "c1_nogram" else " --grammar"
        env = {"RL_SAMPLER_BIN": f"third_party/llama.cpp/build-{nm[3:]}/bin/llama-rl-sampler"} if nm in ("c1_nolf", "c1_avx2") else {}
        T.append(dict(name=nm, kind="local", prio=61, slots=slots, deps=deps, env=env,
                      cmd=f"rm -rf data/{nm} && {PY} scripts/sample.py --split train --limit 20{gram}{extra} "
                          f"--out data/{nm}/rollouts.jsonl && "
                          f"({PY} tests/test_c1_behavior_logprobs.py --rollouts data/{nm}/rollouts.jsonl || true)",
                      check=f"{RES}/checks/c1_behavior_logprobs_{nm}.json"))
    G3 = "models/gguf-laptop-3b"
    T.append(dict(name="gguf-3b-more", kind="local", prio=62, slots=SLOTS, deps=["3b-model"],
                  cmd=f"RL_MODEL=3b RL_GGUF_DIR={G3} {PY} scripts/build_gguf.py --quant Q8_0 --keep-bf16 && "
                      f"{PY} rudra/laptop/compare_gguf.py {G3}/Llama-3.2-3B-Instruct-BF16.gguf --key gguf_bf16_sha256 "
                      "--build-info artifacts/models/BUILD_INFO-Llama-3.2-3B-Instruct.json",
                  check=f"{G3}/Llama-3.2-3B-Instruct-Q8_0.gguf"))
    T.append(c5_llama("runs/3b/r1_pg", "_q8", f"{G3}/Llama-3.2-3B-Instruct-Q8_0.gguf", ["pull:3b", "gguf-3b-more",
                                                                                       "c5llama:r1_pg-3b"], 62, env=B3))
    T.append(c5_llama("runs/3b/r1_pg", "_bf16", f"{G3}/Llama-3.2-3B-Instruct-BF16.gguf", ["c5llama:r1_pg_q8-3b"], 62,
                      env=B3) | {"gate": "mem:9"})       # 6.4 GB of weights: needs more than WSL's default memory
    for g, dep in (("c5_3bq", "c5llama:r1_pg_q8-3b"), ("c5_3bb", "c5llama:r1_pg_bf16-3b")):
        T.append(dict(name=f"gpu:{g}", kind="gpu", group=g, inputs=["runs/3b/r1_pg/c5"], prio=62, deps=[dep]))
        T.append(dict(name=f"pull:{g}", kind="pull", stage=g, deps=[f"gpu:{g}"], prio=62))
    T.append(dict(name="day1-3b", kind="local", prio=63, slots=SLOTS, deps=["3b-model"], gate="mem:9",
                  env={"RL_MODEL": "3b", "RL_DAY1_DTYPE": "bf16"}, cmd=f"{PY} scripts/check_day1.py",
                  check=f"{RES}/3b/checks/day1.json"))
    T.append(dict(name="figdata-3b", kind="local", prio=64, slots=0, gate="pull-3b-prepass",
                  cmd="d=$(ls -d \"$LDLS\"/rudra/down/*-pull-3b-prepass | tail -1) && cp \"$d\"/prepass_base.pt data/3b/r0/ && "
                      f"RL_MODEL=3b {PY} analysis/figdata.py", check=f"{RES}/3b/figdata/q1_r0.npz"))
    T.append(dict(name="manifest", kind="local", prio=70, slots=0,
                  deps=["c1_t1", "c1_t16", "c1_t28", "c1_unified", "c1_norepack", "c1_nogram", "c1_nolf", "c1_avx2",
                        "gguf-3b-more", "pull:c5_3bq", "figdata-3b"],
                  cmd=f"{PY} scripts/manifest.py", check=f"{RES}/manifest.json"))
    for k in REPS:
        T += rep_plan(k)
    T.append(dict(name="smoke-env", kind="local", slots=1, prio=0, cmd=SMOKE_ENV, check="slurm/smoke/env.ok"))
    T = add_smoke(T)
    # the job chains under a fake SLURM (tests/fake_slurm): GPU jobs only, each submitted after its CPU smoke test,
    # resumed across time limits and node failures to exactly what one uninterrupted run gives
    tiny_gguf = "{ [ -f models/tiny/tiny-Q4_K_M.gguf ] || RL_TINY=1 " + PY + " scripts/build_gguf.py; } && "
    for n, script, dep in (("test:chains", "test_chain", "smoke-env"), ("test:chain-failures", "test_chain_failures",
                                                                         "test:chains")):
        T.append(dict(name=n, kind="local", slots=SLOTS, prio=95, deps=[dep],
                      cmd=tiny_gguf + f"mkdir -p {RES}/tests && bash tests/{script}.sh 2>&1 | tee {RES}/tests/{script}.txt;"
                          " test ${PIPESTATUS[0]} -eq 0", check=f"{RES}/tests/{script}.txt"))
    if os.environ.get("NOSWAP", "1") != "0":
        T += noswap_plan(T)
    for t in T:
        t.setdefault("deps", [])
        t.setdefault("env", {})
        t.setdefault("slots", SLOTS if t["kind"] == "async" else 0)
    return T


# the main run's sampling runs whose .run.json says the system swapped (under WSL's 7.6 GB memory limit, two samplers
# side by side; nothing in the replicates swapped, run at 11 GB): rerun one at a time with the same command,
# checked token for token against the first run (scripts/rerun_swapped.py, README: swap reruns)
SWAPPED_EVALS = ["base", "dpo-r1", "pg-r1", "naive-r1", "pg-r2", "dpo-r3", "pg-r3", "kto-r1", "kto-signal-r1",
                 "kto-pairs-r1", "sft-r1", "pgnostd-r1", "pg-r1-attn", "async-v12", "async2-v12",
                 "pg-r1-s1", "pg-r1-s2", "naive-r1-s1", "naive-r1-s2", "base-repro", "pg-r1-repro", "dpo-r1-repro",
                 "naive-r1-repro", "pg-r2-repro", "dpo-r2-repro", "base-twoshot"]
SWAPPED_EVALS_3B = ["base", "dpo-r1", "pg-r1"]


def noswap_plan(main: list) -> list:
    """Rerun the swapped evaluations in place (same command and environment), round 0's and the two-shot round 0's
    sampling and C1's sample into new folders, and the CPU checks C2-C4 and KTO here (they first ran in the
    development workspace). One at a time (all slots). The 1B evaluations' reruns ran clean under 7.6 GB; the 3B ones
    (about 4 GB per process) are done again under WSL's 11 GB as noswap11.eval:3b-* (gate mem:10), as are round 0
    and C1."""
    by = {t["name"]: t for t in main}
    T = []
    for i, n in enumerate(SWAPPED_EVALS):
        t = by[f"eval:{n}"]
        T.append(dict(name=f"noswap.eval:{n}", kind="local", slots=SLOTS, env=dict(t.get("env", {})),
                      prio=60 + i * 0.01,
                      cmd=f"{PY} scripts/rerun_swapped.py --eval {n} -- {t['cmd']}", check=f"{RES}/rerun/eval-{n}.json"))
    for i, n in enumerate(SWAPPED_EVALS_3B):
        t = by[f"eval:3b-{n}"]
        T.append(dict(name=f"noswap11.eval:3b-{n}", kind="local", slots=SLOTS, env=dict(t.get("env", {})),
                      gate="mem:10", prio=61 + i * 0.01,
                      cmd=f"{PY} scripts/rerun_swapped.py --eval {n} -- {t['cmd']}",
                      check=f"{RES}/3b/rerun/eval-{n}.json"))
    for name, src, env in (("r0", "data/r0", {}), ("r0-twoshot", "data/r0-twoshot", {"RL_FEWSHOT": "2"})):
        new = f"{src}-rerun"
        T.append(dict(name=f"noswap.{name}", kind="local", slots=SLOTS, env=env, prio=62, gate="mem:10",
                      cmd=f"{PY} scripts/rerun_swapped.py --old {src}/rollouts.jsonl --new {new}/rollouts.jsonl "
                          f"--tag {name} -- {PY} scripts/sample_shards.py --parallel 2 --threads-total {THREADS * SLOTS} "
                          f"--split train --round 0 --grammar" + (f" --limit {LIMIT}" if LIMIT else "")
                          + f" --out {new}/rollouts.jsonl",
                      check=f"{RES}/rerun/{name}.json"))
    T.append(dict(name="noswap.c1", kind="local", slots=SLOTS, prio=62, gate="mem:10",
                  cmd=f"{PY} scripts/rerun_swapped.py --old data/c1/rollouts.jsonl --new data/c1-rerun/rollouts.jsonl "
                      f"--tag c1 -- {PY} scripts/sample.py --split train --limit 20 --grammar "
                      f"--out data/c1-rerun/rollouts.jsonl && "
                      f"{PY} tests/test_c1_behavior_logprobs.py --rollouts data/c1-rerun/rollouts.jsonl",
                  check=f"{RES}/checks/c1_behavior_logprobs_c1-rerun.json"))
    # C2-C4 and the KTO check on the laptop (CPU): C3 and KTO compare with TRL on the tiny model
    T.append(dict(name="noswap.checks", kind="local", slots=SLOTS, prio=59, deps=[],
                  cmd=f"{PY} -m pip install -q trl==1.19.0 && "
                      f"{{ [ -f models/tiny-hf/config.json ] || {PY} tests/make_tiny_model.py --out models/tiny-hf "
                      f"--sft-steps 600; }} && "
                      f"{PY} tests/test_c2_toy_bandit.py && {PY} tests/test_c3_dpo_reference.py && "
                      f"{PY} tests/test_c4_onpolicy_limit.py && {PY} tests/test_kto.py",
                  check=f"{RES}/tiny/checks/kto_reference.json"))
    return T


def rep_plan(k: int) -> list:
    """Replicate k: rounds 1-3 with every variant and ablation, 3B and both async runs again, on training data
    sampled with other seeds (config.py); evaluation is the same (seed 7, same tasks).  Not repeated: the base
    model's evaluation (identical), the training-seed runs (replicate 0 has them), the checks and benchmarks."""
    ns, lab = f"rep{k}.", f"rep{k}-"
    where = dict(root=str(W / f"rl-rep{k}"), remote=f"{GROUP}/rl-rep{k}", lab=lab)
    d = 0.1 * k                      # replicate 1 before replicate 2 at the same step
    T = [dict(name="setup", kind="local", slots=0, prio=d, cmd=f"bash rudra/make_replicate.sh {k}",
              check=f"../rl-rep{k}/REPLICATE", main=True),
         dict(name="setup-rudra", kind="remote", prio=d, args=f"replicate {k}", expect=f"@@REPLICATE {k} ok",
              main=True)]
    T.append(sample_round("r0", 0, "data/r0", None, ["setup"], 1 + d))
    T.append(dict(name="gpu:r1", kind="gpu", group="r1", inputs=["data/r0"], deps=["r0", "setup-rudra"], prio=1 + d))
    for s_ in ("r1", "r1b", "r1x"):
        T.append(dict(name=f"pull:{s_}", kind="pull", stage=s_, deps=["gpu:r1"], prio=1 + d))
    T.append(sample_round("r1s", 1, "data/r1", "runs/r1_pg/adapter.gguf", ["pull:r1"], 2 + d))
    T.append(dict(name="gpu:r2", kind="gpu", group="r2", inputs=["data/r1"], deps=["r1s"], prio=2 + d))
    for s_ in ("r2", "r2b"):
        T.append(dict(name=f"pull:{s_}", kind="pull", stage=s_, deps=["gpu:r2"], prio=2 + d))
    T.append(sample_round("r2s", 2, "data/r2", "runs/r2_pg/adapter.gguf", ["pull:r2"], 3 + d))
    T.append(dict(name="gpu:r3", kind="gpu", group="r3", inputs=["data/r2"], deps=["r2s"], prio=3 + d))
    T.append(dict(name="pull:r3", kind="pull", stage="r3", deps=["gpu:r3"], prio=3 + d))
    for n, run, dep in (("pg-r1", "r1_pg", "pull:r1"), ("dpo-r1", "r1_dpo", "pull:r1b"),
                        ("naive-r1", "r1_naive", "pull:r1b"), ("kto-r1", "r1_kto", "pull:r1b"),
                        ("pg-r2", "r2_pg", "pull:r2"), ("dpo-r2", "r2_dpo", "pull:r2b"),
                        ("pg-r2-nostale", "r2_pg_nostale", "pull:r2b"),
                        ("pg-r3", "r3_pg", "pull:r3"), ("dpo-r3", "r3_dpo", "pull:r3")):
        T.append(ev(n, f"runs/{run}/adapter.gguf", [dep], (8 if n != "kto-r1" else 15) + d))
    for n, run in (("pgnostd-r1", "r1_pg_nostd"), ("kto-pairs-r1", "r1_kto_pairs"), ("kto-signal-r1", "r1_kto_signal"),
                   ("pg-r1-attn", "r1_pg_attn"), ("sft-r1", "sft_r1")):
        T.append(ev(n, f"runs/{run}/adapter.gguf", ["pull:r1x"], 20 + d))
    T.append(dict(name="async2", kind="async", run="async2", chunk_tasks=16, deps=["r2s"], prio=12 + d))
    T.append(ev("async2-v12", "data/async2/policies/v12/adapter.gguf", ["async2"], 21 + d))
    T.append(dict(name="async", kind="async", run="async", chunk_tasks=8, deps=["async2"], prio=14 + d))
    T.append(ev("async-v12", "data/async/policies/v12/adapter.gguf", ["async"], 21 + d))
    T.append(sample_round("3b-r0", 0, "data/3b/r0", None, ["r2s"], 13 + d, env=B3, parallel=1))
    T.append(dict(name="gpu:3b", kind="gpu", group="3b", inputs=["data/3b/r0"], deps=["3b-r0"], prio=13 + d))
    T.append(dict(name="pull:3b", kind="pull", stage="3b", deps=["gpu:3b"], prio=13 + d))
    T.append(ev("pg-r1", "runs/3b/r1_pg/adapter.gguf", ["pull:3b"], 22 + d, env=B3, slots=SLOTS) | {"name": "eval:3b-pg-r1"})
    T.append(ev("dpo-r1", "runs/3b/r1_dpo/adapter.gguf", ["pull:3b"], 22 + d, env=B3, slots=SLOTS) | {"name": "eval:3b-dpo-r1"})
    for t in T:
        t["name"] = ns + t["name"]
        t["deps"] = [ns + x for x in t.get("deps", [])]
        if not t.pop("main", False):
            t.update(where)
        else:
            t["lab"] = lab
    return T


# what goes to ldls\laptop-run\export (for the report and GitHub): results, statistics, logs of every run, and the
# rollouts / held-out completions themselves (the brief asks for rollout files); never models or adapters
EXPORT = ["results/**/*", "data/**/round_stats.json", "data/**/calibration/*", "data/**/*.run.json",
          "data/**/*.sampler.json", "data/**/mine_pairs_stdout.txt", "data/async*/log.jsonl",
          "data/async*/trainer_state.json", "data/async*/policies/*/meta.json",
          "data/r[0-9]/rollouts.jsonl", "data/r[0-9]/rollouts.masks.json", "data/r[0-9]/pairs_tok.jsonl",
          "data/r0-twoshot/rollouts.jsonl", "data/3b/r0/rollouts.jsonl", "data/3b/r0/rollouts.masks.json",
          "data/3b/r0/pairs_tok.jsonl", "data/c1*/rollouts.jsonl", "data/eval/*.jsonl", "data/eval/*.masks.json",
          "data/3b/eval/*.jsonl", "data/bench/*.jsonl", "runs/**/config.json", "runs/**/summary.json",
          "runs/**/log.jsonl", "runs/**/export.json", "runs/**/c5/*.json", "slurm/chains/*.json", "slurm/logs/*.out",
          "slurm/smoke/passed/*.json", "slurm/smoke/logs/*.json", "slurm/smoke/logs/*.log",
          "models/gguf*/BUILD_INFO*.json"]


# ------------------------------------------------------------------------------------------------ helpers
def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(W / "worker.log", "a") as f:
        f.write(line + "\n")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_state(name: str) -> dict:
    f = STATE / (name.replace(":", "_") + ".json")
    return json.loads(f.read_text()) if f.exists() else {"status": "pending"}


def save_state(name: str, st: dict) -> None:
    f = STATE / (name.replace(":", "_") + ".json")
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(f)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ the helper
def helper_alive() -> float:
    try:
        return time.time() - (H / "alive.txt").stat().st_mtime
    except OSError:
        return 1e9


def q_put(kind: str, label: str, body: str) -> str:
    sf = STATE / "seq"
    n = int(sf.read_text()) + 1 if sf.exists() else 1
    sf.write_text(str(n))
    name = f"L{n:05d}-{label}"
    tmp = QUEUE / f"{name}.writing"
    tmp.write_text(body, newline="\n")
    tmp.replace(QUEUE / f"{name}.{kind}")
    return name


def q_sh(label: str, args: str, timeout: int = 300, remote: str = REMOTE) -> str:
    return q_put("sh", label, f"# timeout: {timeout}\nmain() {{\ncd {remote} || exit 1\n"
                              f"bash rudra/gpu_stage.sh {args}\n}}\nmain </dev/null\n")


def q_result(name: str):
    rc = OUT / f"{name}.rc"
    if not rc.exists():
        return None
    try:
        code = int(rc.read_text(encoding="utf-8-sig", errors="replace").strip() or "255")
    except ValueError:
        return None
    out = (OUT / f"{name}.out").read_text(errors="replace") if (OUT / f"{name}.out").exists() else ""
    err = (OUT / f"{name}.err").read_text(errors="replace") if (OUT / f"{name}.err").exists() else ""
    return code, out, err


def gate_ok(gate: str) -> bool:
    """A pull Claude queued through the helper (NNNN-<gate>.pull) has finished without error, or (file:<path>)
    a file in the repository exists (e.g. the marker rudra/get_3b.sh writes when the 3B download is complete)."""
    if "|" in gate:
        return any(gate_ok(g) for g in gate.split("|"))
    if gate.startswith("mem:"):                  # WSL memory of at least N GB (C:\\Users\\<you>\\.wslconfig)
        kb = int(next(ln.split()[1] for ln in open("/proc/meminfo") if ln.startswith("MemTotal")))
        return kb / 2**20 >= float(gate[4:])
    if gate.startswith("file:"):
        return (REPO / gate[5:]).exists()
    for rc in OUT.glob(f"*-{gate}.rc"):
        if rc.read_text(encoding="utf-8-sig", errors="replace").strip() == "0":
            return True
    return False


def at_lines(out: str, tag: str) -> list:
    return [ln[2:].split() for ln in out.splitlines() if ln.startswith("@@" + tag + " ")]


def safe_unpack(tar_path: Path, dest: Path) -> int:
    n = 0
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            p = os.path.normpath(m.name)
            if p.startswith("..") or os.path.isabs(p) or not (m.isfile() or m.isdir()) \
                    or p.split("/")[0] not in ("runs", "results", "data", "slurm"):
                raise RuntimeError(f"unexpected entry {m.name} in {tar_path.name}")
            n += m.isfile()
        t.extractall(dest, filter="data")
    return n


# ------------------------------------------------------------------------------------------------ the worker
class Worker:
    def __init__(self) -> None:
        self.tasks = plan()
        self.by = {t["name"]: t for t in self.tasks}
        self.st = {t["name"]: load_state(t["name"]) for t in self.tasks}
        self.stage_info: dict = {}           # lab + stage -> (state, info, tar, size, sha)
        self.status_q: dict = {}             # lab -> the outstanding status query (one per remote folder)
        self.status_at: dict = {}
        self.last_pull = 0.0
        self.last_mirror = 0.0
        self.hello_q: str | None = None
        self.hello_ok = (STATE / "hello.ok").exists()

    def hello(self) -> None:
        """Once: Rudra has the new code (gpu_stage.sh list) and its inbox/outbox folders exist."""
        if self.hello_ok:
            return
        if not self.hello_q:
            self.hello_q = q_sh("hello", "list", timeout=180)
            return
        r = q_result(self.hello_q)
        if r is None:
            return
        if r[0] == 0 and "r1 (group r1" in r[1]:
            self.hello_ok = True
            (STATE / "hello.ok").write_text(now())
            log("Rudra answered: GPU stages available")
        else:
            log(f"Rudra hello failed (rc {r[0]}): {(r[1] + r[2])[-400:]}; asking again")
            self.hello_q = None

    # ---- bookkeeping
    def set(self, name: str, **kw) -> None:
        self.st[name].update(kw)
        save_state(name, self.st[name])

    def done(self, name: str) -> bool:
        return self.st[name]["status"] == "done"

    def slots_used(self) -> int:
        return sum(self.by[n]["slots"] for n, s in self.st.items()
                   if s["status"] == "running" and self.by[n]["kind"] in ("local", "async") and s.get("pid"))

    def ready(self, t: dict) -> bool:
        if self.st[t["name"]]["status"] != "pending":
            return False
        if any(not self.done(d) for d in t["deps"]):
            return False
        return not t.get("gate") or gate_ok(t["gate"])

    def blocked(self, t: dict) -> bool:
        return any(self.st[d]["status"] == "failed" or (d in self.by and self.blocked(self.by[d])) for d in t["deps"])

    def fail(self, name: str, why: str) -> None:
        self.set(name, status="failed", why=why[-3000:], ended=now())
        log(f"FAILED {name}: {why.strip().splitlines()[-1] if why.strip() else why}")

    # ---- local tasks: a detached shell that writes its exit code, so a restarted worker can pick it up
    def env_for(self, t: dict) -> dict:
        e = dict(os.environ)
        e.update({"RL_THREADS": str(THREADS), "PYTHONUNBUFFERED": "1", "LDLS": str(LDLS)})
        e.update(t.get("env", {}))
        return e

    def start_local(self, t: dict, cmd: str | None = None) -> None:
        name = t["name"]
        logf = LOGS / (name.replace(":", "_") + ".log")
        rcf = STATE / (name.replace(":", "_") + ".rc")
        rcf.unlink(missing_ok=True)
        wrapped = f"cd {troot(t)} && {{ {cmd or t['cmd']} ; }} >> {logf} 2>&1; echo $? > {rcf}"
        with open(logf, "a") as f:
            f.write(f"\n===== {now()} {name}: {cmd or t['cmd']}\n")
        p = subprocess.Popen(["bash", "-c", wrapped], env=self.env_for(t), start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.set(name, status="running", pid=p.pid, started=now(), why=None)
        log(f"start {name} (pid {p.pid})")

    def poll_local(self, t: dict) -> None:
        name = t["name"]
        rcf = STATE / (name.replace(":", "_") + ".rc")
        if rcf.exists():
            try:
                rc = int(rcf.read_text().strip() or "1")
            except ValueError:
                return
            if rc == 0 and (not t.get("check") or (troot(t) / t["check"]).exists()):
                self.set(name, status="done", ended=now(), pid=None)
                log(f"done {name}")
            else:
                tail = (LOGS / (name.replace(":", "_") + ".log")).read_text(errors="replace")[-2500:]
                self.set(name, pid=None)
                self.fail(name, f"exit {rc}" + ("" if rc else f", {t.get('check')} missing") + "\n" + tail)
        elif not pid_alive(self.st[name].get("pid") or 0):
            self.set(name, pid=None)
            self.fail(name, "the process ended without an exit code (killed?)")

    # ---- GPU groups: push the inputs, submit
    def step_gpu(self, t: dict) -> None:
        name, s = t["name"], self.st[t["name"]]
        ph = s.get("phase", "pack")
        root, remote, lab = troot(t), tremote(t), tlab(t)
        if ph == "pack":
            if not self.hello_ok:
                return
            tar = UP / f"{lab}{t['group']}-in.tar"
            with tarfile.open(tar, "w") as tf:
                for i in t["inputs"]:
                    p = root / i
                    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()
                                                           and ".shard" not in x.name and "/tmp/" not in str(x))
                    for x in files:
                        tf.add(x, arcname=str(x.relative_to(root)))
                for stg in t.get("smoke_stages", []):     # the laptop's smoke-test passes (slurm/smoke.py)
                    rec = root / "slurm" / "smoke" / "passed" / f"{stg}.json"
                    tf.add(rec, arcname=str(rec.relative_to(root)))
            # main run: into inbox/ under its own name; a replicate's tar gets the name its stages.py expects
            dest = f"{remote}/inbox/" + (f"{t['group']}-in.tar" if lab else "")
            self.set(name, status="running", phase="push", sha=sha256(tar), started=now(), tar=tar.name,
                     q=q_put("push", f"{lab}{t['group']}-in", f"{tar.name} {dest}\n"))
            log(f"{name}: pushing {tar.name} ({tar.stat().st_size / 1e6:.1f} MB)")
        elif ph == "push":
            r = q_result(s["q"])
            if r is None:
                return
            if r[0] != 0:
                return self.fail(name, f"push failed: {r[2]}")
            (UP / s.get("tar", f"{t['group']}-in.tar")).unlink(missing_ok=True)
            self.set(name, phase="submit", q=q_sh(f"{lab}{t['group']}-submit", f"submit {t['group']} {s['sha']}",
                                                  remote=remote))
        elif ph == "submit":
            r = q_result(s["q"])
            if r is None:
                return
            stages = at_lines(r[1], "STAGE")
            bad = [x for x in stages if x[2] not in ("QUEUED", "RUNNING", "DONE")]
            if r[0] != 0 or not stages or bad:
                return self.fail(name, f"submit: rc {r[0]}\n{r[1][-2000:]}\n{r[2][-1000:]}")
            self.set(name, status="done", ended=now(), phase="submitted")
            log(f"done {name}: " + "; ".join(" ".join(x[1:3]) for x in stages))

    # ---- GPU stages: wait (shared status query), pull the packed outputs, unpack
    def step_pull(self, t: dict) -> None:
        name, s, stage = t["name"], self.st[t["name"]], t["stage"]
        lab = tlab(t)
        ph = s.get("phase", "wait")
        if s["status"] == "pending":
            self.set(name, status="running", phase="wait", started=now())
        if ph == "wait":
            info = self.stage_info.get(lab + stage)
            if not info:
                return
            if info[0] == "FAILED":
                return self.fail(name, f"GPU stage {stage} failed: {info[1]}\n{info[5] if len(info) > 5 else ''}")
            if info[0] == "DONE" and info[2]:
                self.set(name, phase="pull", tar=info[2], sha=info[4],
                         q=q_put("pull", f"{lab}{stage}-out", f"{tremote(t)}/{info[2]}\n"))
                log(f"{name}: pulling {info[2]} ({int(info[3]) / 1e6:.1f} MB)")
        elif ph == "pull":
            r = q_result(s["q"])
            if r is None:
                return
            f = DOWN / s["q"] / Path(s["tar"]).name
            if r[0] != 0 or not f.exists():
                return self.fail(name, f"pull failed: {r[2]}")
            if sha256(f) != s["sha"]:
                return self.fail(name, "pulled tar has the wrong sha256")
            n = safe_unpack(f, troot(t))
            f.unlink(missing_ok=True)
            self.set(name, status="done", phase="unpacked", ended=now(), files=n)
            log(f"done {name}: {n} files")

    def status_round(self) -> None:
        """One status query per remote folder for every GPU stage someone waits for (at most every POLL_S s)."""
        for lab, q in list(self.status_q.items()):
            r = q_result(q)
            if r is None:
                continue
            tars = {x[1]: x for x in at_lines(r[1], "TAR")}
            for x in at_lines(r[1], "STAGE"):
                stage, state, info = x[1], x[2], " ".join(x[3:])
                tr = tars.get(stage)
                tail = "\n".join(ln for ln in r[1].splitlines() if ln.startswith("    | "))
                self.stage_info[lab + stage] = (state, info, tr[2] if tr else None, tr[3] if tr else 0,
                                                tr[4] if tr else None, tail)
            del self.status_q[lab]
        waiting: dict = {}                   # lab -> (remote folder, stages)
        for t in self.tasks:
            s = self.st[t["name"]]
            if t["kind"] == "pull" and s["status"] in ("pending", "running") and s.get("phase", "wait") == "wait" \
                    and all(self.done(d) for d in t["deps"]):
                waiting.setdefault(tlab(t), (tremote(t), set()))[1].add(t["stage"])
            elif t["kind"] == "async" and s["status"] == "running" and s.get("phase") == "wait":
                waiting.setdefault(tlab(t), (tremote(t), set()))[1].add(t["run"])
        for lab, (remote, stages) in sorted(waiting.items()):
            if lab not in self.status_q and time.time() - self.status_at.get(lab, 0) > POLL_S:
                self.status_q[lab] = q_sh(f"{lab}status", "status " + " ".join(sorted(stages)), timeout=240,
                                          remote=remote)
                self.status_at[lab] = time.time()

    # ---- a one-off command on Rudra's login node (bash rudra/gpu_stage.sh <args>), e.g. making a replicate
    def step_remote(self, t: dict) -> None:
        name, s = t["name"], self.st[t["name"]]
        if s["status"] == "pending":
            if not self.hello_ok:
                return
            self.set(name, status="running", started=now(),
                     q=q_sh(t["name"].replace(".", "-").replace(":", "-"), t["args"], timeout=600))
            log(f"{name}: asking Rudra: gpu_stage.sh {t['args']}")
            return
        r = q_result(s["q"])
        if r is None:
            return
        if r[0] != 0 or t["expect"] not in r[1]:
            return self.fail(name, f"rc {r[0]}\n{r[1][-2000:]}\n{r[2][-1000:]}")
        self.set(name, status="done", ended=now())
        said = [ln for ln in r[1].splitlines() if ln.strip() and not ln.startswith("@@")]
        log(f"done {name}" + (f": {said[-1]}" if said else ""))

    # ---- the asynchronous loop: laptop sampler + Rudra trainer, chunks up and adapters down through the helper
    def step_async(self, t: dict) -> None:
        name, s, run = t["name"], self.st[t["name"]], t["run"]
        root = troot(t) / "data" / run
        remote, lab = tremote(t), tlab(t)
        ph = s.get("phase", "start")
        if ph == "start":
            (root / "policies").mkdir(parents=True, exist_ok=True)
            (root / "STOP").unlink(missing_ok=True)
            self.start_local(t, f"{PY} scripts/async_sampler.py --root data/{run} --worker 0 --of 1 "
                                f"--chunk-tasks {t['chunk_tasks']}")
            self.set(name, phase="loop", sent=[], k=0, submitted=False, q=None, qkind=None, stop=False)
            return
        if ph in ("wait", "pull"):            # trainer done: pull its logs (the stage's outputs) like a stage
            return self.step_pull({**t, "stage": run, "deps": []})
        # sampler process
        rcf = STATE / (name.replace(":", "_") + ".rc")
        sampler_done = rcf.exists()
        if sampler_done and s.get("pid"):
            self.set(name, pid=None)          # its slots are free again
        if sampler_done and rcf.read_text().strip() not in ("0",) and not s.get("stop"):
            return self.fail(name, "async sampler failed:\n" + (LOGS / (name + ".log")).read_text(errors="replace")[-2000:])
        if s.get("q"):
            r = q_result(s["q"])
            if r is None:
                return
            kind = s["qkind"]
            self.set(name, q=None, qkind=None)
            if r[0] != 0:
                log(f"{name}: helper {kind} failed (rc {r[0]}): {r[2][-300:]}; retrying")
                return
            if kind == "push":
                self.set(name, sent=s["sent"] + s["sending"], sending=[], need_sync=True)
                (UP / s["tar"]).unlink(missing_ok=True)
            elif kind == "sync":
                self.set(name, need_sync=False)
                lat = at_lines(r[1], "LATEST")
                stop = at_lines(r[1], "STOP")
                stg = at_lines(r[1], "STAGE")
                total = at_lines(r[1], "SYNC")
                k = int(lat[0][2]) if lat else 0
                have_gguf = lat and lat[0][3] == "gguf"
                if stg and stg[0][2] == "FAILED":
                    (root / "STOP").touch()
                    return self.fail(name, f"async trainer failed: {' '.join(stg[0][3:])}\n{r[1][-1500:]}")
                n_remote = int(total[0][5]) if total else 0
                if not s["submitted"] and n_remote >= 2:
                    self.set(name, submitted="pending")
                if k > s["k"] and have_gguf:
                    self.set(name, want_k=k)
                if stop and stop[0][2] == "1":
                    (root / "STOP").touch()
                    self.set(name, stop=True)
            elif kind == "smokepush":
                (UP / s["tar"]).unlink(missing_ok=True)
                self.set(name, smoke_sent=True)
            elif kind == "submit":
                stg = at_lines(r[1], "STAGE")
                if not stg or stg[0][2] not in ("QUEUED", "RUNNING", "DONE"):
                    return self.fail(name, f"trainer submission failed:\n{r[1][-2000:]}")
                self.set(name, submitted=True)
                log(f"{name}: trainer submitted ({' '.join(stg[0][2:])})")
            elif kind == "pull":
                k = s["pulling"]
                f = DOWN / s["qname"] / "adapter.gguf"
                if f.exists():
                    vd = root / "policies" / f"v{k}"
                    vd.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, vd / "adapter.gguf.tmp")
                    (vd / "adapter.gguf.tmp").replace(vd / "adapter.gguf")
                    (root / "policies" / "LATEST.tmp").write_text(f"{k}\n")
                    (root / "policies" / "LATEST.tmp").replace(root / "policies" / "LATEST")
                    shutil.rmtree(DOWN / s["qname"], ignore_errors=True)
                    self.set(name, k=k)
                    log(f"{name}: policy v{k} is now the sampler's")
            return
        # nothing outstanding: decide the next helper call
        if s.get("submitted") == "pending" and not s.get("smoke_sent"):   # the smoke-test passes go first
            base = f"{run}-smoke.tar"
            tar = lab + base
            with tarfile.open(UP / tar, "w") as tf:
                for stg in t.get("smoke_stages", []):
                    rec = troot(t) / "slurm" / "smoke" / "passed" / f"{stg}.json"
                    tf.add(rec, arcname=str(rec.relative_to(troot(t))))
            q = q_put("push", f"{lab}{run}-smoke", f"{tar} {remote}/inbox/" + (base if lab else "") + "\n")
            return self.set(name, q=q, qkind="smokepush", tar=tar)
        if s.get("submitted") == "pending":
            q = q_sh(f"{lab}{run}-submit", f"submit {run}", remote=remote)
            return self.set(name, q=q, qkind="submit")
        if s.get("want_k", 0) > s["k"]:
            k = s["want_k"]
            q = q_put("pull", f"{lab}{run}-v{k}", f"{remote}/data/{run}/policies/v{k}/adapter.gguf\n")
            return self.set(name, q=q, qkind="pull", pulling=k, qname=q)
        if s.get("stop") and sampler_done:
            log(f"{name}: trainer reached its target; sampler stopped; pulling the trainer's logs")
            return self.set(name, phase="wait", status="running")
        if s.get("need_sync"):                # Rudra unpacks what was just pushed
            q = q_sh(f"{lab}{run}-sync", f"sync {run}", timeout=120, remote=remote)
            return self.set(name, q=q, qkind="sync", synced=time.time())
        new = sorted(p.name[:-len(".sampler.json")] for p in (root / "rollouts").glob("chunk_L*.sampler.json")
                     if p.name[:-len(".sampler.json")] not in s["sent"])
        if new and self.hello_ok:
            base = f"{run}-chunk-{new[0].split('_')[-1]}.tar"
            tar = lab + base
            with tarfile.open(UP / tar, "w") as tf:
                for c in new:
                    for f in sorted((root / "rollouts").glob(c + ".*"), key=lambda x: x.name.endswith(".sampler.json")):
                        tf.add(f, arcname=f.name)
            q = q_put("push", f"{lab}{run}-chunks", f"{tar} {remote}/inbox/" + (base if lab else "") + "\n")
            return self.set(name, q=q, qkind="push", sending=new, tar=tar)
        if s["sent"] and time.time() - s.get("synced", 0) > SYNC_S:     # nothing new: ask for the newest policy
            q = q_sh(f"{lab}{run}-sync", f"sync {run}", timeout=120, remote=remote)
            self.set(name, q=q, qkind="sync", synced=time.time())

    # ---- main loop
    def mirror(self) -> None:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "logs").mkdir(exist_ok=True)
        summary = {"time": now(), "helper_seconds_since_alive": round(helper_alive()), "repo": self.commit,
                   "slots_used": self.slots_used(), "tasks": {}}
        for t in self.tasks:
            s = self.st[t["name"]]
            st = s["status"]
            if st == "pending" and self.blocked(t):
                st = "blocked"
            elif st == "pending" and t.get("gate") and not gate_ok(t["gate"]):
                st = f"waiting for {t['gate']}"
            summary["tasks"][t["name"]] = {"status": st, **{k: s[k] for k in ("phase", "started", "ended", "why")
                                                             if s.get(k)}}
        tmp = RUN / "status.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1))
        tmp.replace(RUN / "status.json")
        if time.time() - self.last_mirror > 60:
            self.last_mirror = time.time()
            for f in list(LOGS.glob("*.log")) + [W / "worker.log"]:
                d = RUN / "logs" / f.name
                if not d.exists() or d.stat().st_mtime < f.stat().st_mtime:
                    data = f.read_bytes()[-200_000:]
                    d.write_bytes(data)

    def export(self) -> None:
        """Copy new or changed outputs to ldls\\laptop-run\\export (every 5 minutes)."""
        if time.time() - getattr(self, "last_export", 0) < 300:
            return
        self.last_export = time.time()
        n = 0
        roots = [(REPO, RUN / "export")] + [(W / f"rl-rep{k}", RUN / "export" / f"rep{k}") for k in REPS]
        for pat, (root, dest) in ((p, r) for r in roots for p in EXPORT):
            for f in root.glob(pat):
                if not f.is_file() or "/tmp/" in str(f) or ".shard" in f.name or f.suffix in (".gguf", ".pt"):
                    continue
                d = dest / f.relative_to(root)
                st = f.stat()
                # whole seconds: the Windows folder keeps mtimes at 100 ns, so exact float comparisons never match
                if d.exists() and d.stat().st_size == st.st_size and int(d.stat().st_mtime) >= int(st.st_mtime):
                    continue
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d)
                n += 1
        if n:
            log(f"exported {n} files to {RUN / 'export'}")

    def update(self) -> None:
        if not UPDATE or time.time() - self.last_pull < 600:
            return
        self.last_pull = time.time()
        r = subprocess.run(["git", "-C", str(REPO), "pull", "-q", "--ff-only"], capture_output=True, text=True)
        self.commit = subprocess.run(["git", "-C", str(REPO), "log", "--oneline", "-1"], capture_output=True,
                                     text=True).stdout.strip()
        if r.returncode != 0:
            log(f"git pull failed: {r.stderr.strip()[:200]}")
        for k in REPS:                       # the replicates run the same code
            c = W / f"rl-rep{k}"
            if (c / "REPLICATE").exists():
                rr = subprocess.run(["git", "-C", str(c), "pull", "-q", "--ff-only"], capture_output=True, text=True)
                if rr.returncode != 0:
                    log(f"git pull in {c.name} failed: {rr.stderr.strip()[:200]}")
        if Path(__file__).stat().st_mtime != SELF_MTIME:
            log("worker.py changed: restarting (running sampler processes keep going)")
            os.execv(sys.executable, [sys.executable, __file__])

    def retries(self) -> None:
        d = RUN / "retry"
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            n = f.name.replace("_", ":", 1) if f.name not in self.by else f.name
            if n in self.by and self.st[n]["status"] in ("failed", "done"):     # done: an explicit redo
                t = self.by[n]                 # forget the stage status that made it fail (it may have been resubmitted)
                self.stage_info.pop(tlab(t) + (t.get("stage") or t.get("run") or ""), None)
                self.st[n] = {"status": "pending"}
                save_state(n, self.st[n])
                log(f"retry {n}")
            f.unlink(missing_ok=True)

    def run(self) -> None:
        for d in (STATE, LOGS, RUN, QUEUE, UP, DOWN):
            d.mkdir(parents=True, exist_ok=True)
        self.commit = subprocess.run(["git", "-C", str(REPO), "log", "--oneline", "-1"], capture_output=True,
                                     text=True).stdout.strip()
        self.last_pull = time.time()
        log(f"worker started at {self.commit}; {len(self.tasks)} tasks, {SLOTS} slots x {THREADS} threads")
        for t in self.tasks:                 # a task whose output exists from an earlier start counts as done
            s = self.st[t["name"]]
            if s["status"] == "running" and t["kind"] == "local" and not s.get("pid"):
                self.set(t["name"], status="pending")
        warned = 0.0
        while True:
            try:
                self.retries()
                self.hello()
                self.status_round()
                for t in self.tasks:
                    s = self.st[t["name"]]
                    if s["status"] != "running":
                        continue
                    k = t["kind"]
                    if k == "local":
                        self.poll_local(t)
                    elif k == "gpu":
                        self.step_gpu(t)
                    elif k == "pull":
                        self.step_pull(t)
                    elif k == "async":
                        self.step_async(t)
                    elif k == "remote":
                        self.step_remote(t)
                waiting_for_slots = False
                for t in sorted(self.tasks, key=lambda x: x["prio"]):
                    if not self.ready(t):
                        continue
                    k = t["kind"]
                    if k in ("local", "async"):
                        if t["slots"] and (waiting_for_slots or self.slots_used() + t["slots"] > SLOTS):
                            waiting_for_slots = True    # it starts as soon as enough slots are free
                            continue
                        if k == "local":
                            self.start_local(t)
                        else:
                            self.step_async(t)
                    elif k == "gpu":
                        self.step_gpu(t)
                    elif k == "pull":
                        self.step_pull(t)
                    elif k == "remote":
                        self.step_remote(t)
                if helper_alive() > 120 and time.time() - warned > 600:
                    warned = time.time()
                    log("the Rudra helper (rudra.ps1) has not answered for "
                        f"{helper_alive() / 60:.0f} min: is its window still open?")
                self.mirror()
                self.export()
                if all(self.st[t["name"]]["status"] in ("done", "failed") or self.blocked(t) for t in self.tasks):
                    left = [n for n, s in self.st.items() if s["status"] != "done"]
                    log("all tasks finished" + (f"; not done: {', '.join(left)}" if left else ""))
                    if not left:             # last copies before stopping: the export and the logs, unthrottled
                        self.last_export = self.last_mirror = 0
                        self.export()
                        self.mirror()
                        log("everything is exported; the worker stops")
                        self.last_mirror = 0
                        self.mirror()
                        return
                    self.mirror()
                self.update()
            except Exception:  # noqa: BLE001  (keep going; the traceback goes to the log)
                log("worker error:\n" + traceback.format_exc())
            time.sleep(5)


if __name__ == "__main__":
    Worker().run()
