"""Project settings in one place.  Every script imports this file.

Paths can be overridden with environment variables (useful on Param Rudra, where the repository
lives somewhere else):  RL_LLAMA_CPP, RL_HF_DIR, RL_GGUF_DIR, RL_LAB_DIR.
RL_TINY=1 switches every model path to the tiny smoke-test model (tests/make_tiny_model.py).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- engine (same commit as Project 1)
LLAMA_CPP_COMMIT = "2bc46baa9207d098d03741ac394e7faaf1a955b6"
LLAMA_CPP_DIR = Path(os.environ.get("RL_LLAMA_CPP", ROOT / "third_party" / "llama.cpp"))
BIN_DIR = LLAMA_CPP_DIR / "build" / "bin"
SAMPLER_BIN = Path(os.environ.get("RL_SAMPLER_BIN", BIN_DIR / "llama-rl-sampler"))   # override: diagnostics
# llama.cpp's own gguf package (matches the pinned commit); preferred over any `gguf` installed in the env
GGUF_PY = LLAMA_CPP_DIR / "gguf-py"

# ---------------------------------------------------------------- model (dense family)
# RL_MODEL=3b switches to the bonus run: Llama-3.2-3B-Instruct trained with QLoRA (NF4 base via Bhaskera).
TINY = os.environ.get("RL_TINY", "0") == "1"
MODEL = "tiny" if TINY else os.environ.get("RL_MODEL", "1b").lower()
_MODELS = {
    "1b": ("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct"),
    "3b": ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
}
if TINY:
    HF_MODEL_ID = "tiny (tests/make_tiny_model.py)"
    HF_DIR = ROOT / "models" / "tiny-hf"
    GGUF_DIR = ROOT / "models" / "tiny"
    MODEL_TAG = "tiny"
else:
    HF_MODEL_ID, MODEL_TAG = _MODELS[MODEL]
    HF_DIR = Path(os.environ.get("RL_HF_DIR", ROOT / "models" / "hf" / MODEL_TAG))
    GGUF_DIR = Path(os.environ.get("RL_GGUF_DIR", ROOT / "models" / "gguf"))
GGUF_BF16 = GGUF_DIR / f"{MODEL_TAG}-BF16.gguf"
GGUF_Q4 = GGUF_DIR / f"{MODEL_TAG}-Q4_K_M.gguf"
QLORA = MODEL == "3b"                       # the 3B bonus trains on an NF4 base (QLoRA); 1B uses a bf16 base

# ---------------------------------------------------------------- environment (Lec27, campus text-to-SQL)
LAB_DIR = Path(os.environ.get("RL_LAB_DIR", ROOT / "lab"))
ENV_FILE = ROOT / "env" / "rl_sql_env.py"
# The Llama-3.2 chat template prints "Today Date: <today>" unless date_string is given.  Fix it, or
# the prompt (and therefore mu and pi) would change from one day to the next.
CHAT_DATE = "26 Jul 2024"
FEWSHOT_K = int(os.environ.get("RL_FEWSHOT", "0"))   # worked examples in the shared prefix (0 = none).
# 0 on purpose.  Zero-shot round 0 (real 1B): 61% of train tasks without reward variance (> 60%, the brief's
# retune line).  The suggested retune, 2 worked examples, raised the mean reward (0.113 -> 0.150) but made it
# worse (69%): tier 1 saturates (8 tasks at 8/8), tier 3 drops (0.062 -> 0.040), and the bulk is all-fail
# tiers 3-4.  Zero-shot keeps more signal (82 vs 65 tasks, 96 vs 74 pairs).  README, section 4.

# ---------------------------------------------------------------- the behaviour policy mu (common rules)
SAMPLER = {
    "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
    "G": 8, "max_new_tokens": 384,
    "implementation": "own inverse-CDF draw from softmax(logits / 1.0) over the full vocabulary (double); "
                      "no llama.cpp sampler chain, so no hidden top-k/top-p/min-p",
}
# llama.cpp engine settings that define mu numerically (see tests/test_c1_behavior_logprobs.py):
# flash attention off + f32 KV cache make a token's logprob independent of the batch it was computed in
# (with FA on or an f16 KV cache, one-pass rescoring differs from batched decode by up to ~0.1 nats).
ENGINE = {"fa": "off", "kv_f32": True, "kv_unified": False, "no_mmap": False}
if MODEL == "3b":
    # Project 1: 3B with mmap peaked 1.27 GB higher (5.03 GB at 8k).  f32 KV is 224 KiB/token for 3B, so one
    # KV stream per sequence would hold the 570-token prefix 9 times; the unified cache holds it once.
    ENGINE = {"fa": "off", "kv_f32": True, "kv_unified": True, "no_mmap": True}
EVAL_G = 16
GRAMMAR_FILE = ROOT / "grammars" / "sql_answer.gbnf"
GRAMMAR_TRIGGER = "```[sS][qQ][lL]"
THREADS = int(os.environ.get("RL_THREADS", "8"))

# ---------------------------------------------------------------- training (Part B defaults)
LORA = {"r": 16, "alpha": 32, "dropout": 0.0,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
PG = {"eps": 0.2, "C": 2.0, "beta": 0.02, "passes": 2, "lr": 2e-5, "groups_per_step": 4, "std_norm": True,
      "adv_eps": 1e-4}
DPO = {"beta": 0.1, "lr": 2e-5, "pairs_per_step": 8, "passes": 2}

# ---------------------------------------------------------------- Project 1 hardware record (roofline, Q4)
P1_STREAM_GBS = 33.3                      # STREAM Triad, laptop, 8 P-core threads (Project 1 report, Table I)
# bytes read per decoded token (B / predicted tok/s, Table III) and f16 KV bytes per token (Section III)
P1_WEIGHT_BYTES = 33.3e9 / (16.5 if MODEL == "3b" else 41.5)
KV_BYTES_PER_TOKEN = 114688 if MODEL == "3b" else 32768    # 3B: 28 layers x 8 x 128 x 2 x 2; 1B: 16 x 8 x 64 x 2 x 2

# ---------------------------------------------------------------- folders
_SUB = ("tiny",) if TINY else (("3b",) if MODEL == "3b" else ())   # tiny / 3B outputs never mix with 1B results
# RL_OUTPUT_ROOT: read/write data, runs and results under another folder, e.g. the results pulled from Rudra
# (RL_OUTPUT_ROOT=artifacts/final python analysis/report_figures.py draws the figures from the GitHub copy)
OUTPUT_ROOT = Path(os.environ.get("RL_OUTPUT_ROOT", ROOT)).resolve()
DATA_DIR = OUTPUT_ROOT.joinpath("data", *_SUB)          # prompts, rollouts, pairs, prepass outputs
RUNS_DIR = OUTPUT_ROOT.joinpath("runs", *_SUB)          # adapters and training logs
RESULTS_DIR = OUTPUT_ROOT.joinpath("results", *_SUB)    # csv / json results that go in the report
PLOTS_DIR = RESULTS_DIR / "plots"
GPU_BUDGET = OUTPUT_ROOT / "gpu_budget.csv"

# ---------------------------------------------------------------- replicates (README: replicates)
# An independent copy of the whole pipeline runs in a git worktree next to the repository (rl-rep1, rl-rep2) whose
# REPLICATE file holds its number k.  k changes only where the training data comes from: the sampler seed of every
# round (1000 + round + 100000 k) and of the async loop; evaluation (seed 7), training (seed 0) and every setting
# are the same.  The main repository is replicate 0.
_REP_FILE = ROOT / "REPLICATE"
REPLICATE = int(_REP_FILE.read_text().strip()) if _REP_FILE.exists() else 0
SEED_OFFSET = 100_000 * REPLICATE
