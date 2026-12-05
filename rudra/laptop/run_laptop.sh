#!/usr/bin/env bash
# The laptop half of the project (Param Rudra is GPU-only for this course since 5 Dec): sets up ~/ldls-laptop in
# WSL and starts rudra/laptop/worker.py, which samples every round, evaluates every model and runs the CPU checks,
# and hands rollouts to Rudra's GPU stages (and gets adapters back) through the helper window.
#
# Before starting:  Windows power settings "never sleep when plugged in", charger in, the helper window
# (rudra.ps1) running.  Then, in WSL (Ubuntu):
#
#     bash /mnt/c/Users/jain2/Documents/ldls/run_laptop.sh
#
# Keep the WSL window open; Ctrl+C stops the worker (running samplers finish their part; starting this again
# picks everything up where it was).  Progress: ldls\laptop-run\status.json and ldls\laptop-run\logs\.
set -euo pipefail
LDLS="${LDLS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
case "$LDLS" in */rudra/laptop) LDLS=/mnt/c/Users/jain2/Documents/ldls ;; esac   # started from inside the repo
export LDLS
W="${HOME}/ldls-laptop"
REPO=https://github.com/vedikajain2004/ldls-offpolicy-rl
say() { echo; echo "== $*"; }

say "1/5 tools"
missing=""
for t in gcc g++ cmake make git python3 curl; do command -v "$t" >/dev/null || missing="$missing $t"; done
python3 -c "import venv, ensurepip" 2>/dev/null || missing="$missing python3-venv"
if [ -n "$missing" ]; then
  echo "missing:$missing"
  echo "install them once with:  sudo apt update && sudo apt install -y build-essential cmake git python3-venv curl"
  exit 3
fi
[ -d "$LDLS/rudra/queue" ] || { echo "no helper folder at $LDLS/rudra (set LDLS=/mnt/c/.../ldls)"; exit 3; }
echo "ok: $(gcc --version | head -1), $(python3 --version), $(nproc) CPUs, $(free -g | awk '/Mem:/{print $2}') GB in WSL"

say "2/5 repository in $W/rl-final"
mkdir -p "$W"
if [ -d "$W/rl-final/.git" ]; then git -C "$W/rl-final" pull -q --ff-only; else git clone -q "$REPO" "$W/rl-final"; fi
cd "$W/rl-final"; echo "commit $(git log --oneline -1)"
# the copy in the Windows folder can be older than the repository's: run the repository's from here on
if [ -z "${RL_LAPTOP_REEXEC:-}" ] && ! cmp -s "${BASH_SOURCE[0]}" rudra/laptop/run_laptop.sh; then
  echo "(running the repository's newer run_laptop.sh)"; RL_LAPTOP_REEXEC=1 exec bash rudra/laptop/run_laptop.sh
fi

say "3/5 Python environment (transformers, numpy; torch for CPU only, for the GGUF builds and the fp32 checks)"
[ -d "$W/venv" ] || python3 -m venv "$W/venv"
# shellcheck disable=SC1091
source "$W/venv/bin/activate"
if [ ! -f "$W/venv/.ok" ]; then
  pip install -q --upgrade pip
  pip install -q "transformers>=4.48" jinja2 numpy psutil safetensors
  pip install -q torch --index-url https://download.pytorch.org/whl/cpu \
    || echo "WARNING: torch (CPU) did not install: the laptop GGUF rebuild, engine accuracy and day-1 checks will fail"
  touch "$W/venv/.ok"
fi
python -c "import transformers, numpy; print('transformers', transformers.__version__, 'numpy', numpy.__version__)"
python -c "import torch; print('torch', torch.__version__)" 2>/dev/null || true

say "4/5 llama.cpp (pinned commit) and our sampler"
if [ ! -x third_party/llama.cpp/build/bin/llama-rl-sampler ]; then
  python scripts/build_llamacpp.py --jobs "$(nproc)" 2>&1 | tail -5
fi
ls -la third_party/llama.cpp/build/bin/llama-rl-sampler

say "5/5 the 1B model: Q4_K_M GGUF and tokenizer (copied from Rudra by the helper; sha256 checked)"
mkdir -p models/gguf models/hf
if [ ! -f models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf ]; then
  D=$(ls -d "$LDLS"/rudra/down/*-pull-laptop-model 2>/dev/null | tail -1 || true)
  [ -n "$D" ] && [ -f "$D/Llama-3.2-1B-Instruct-Q4_K_M.gguf" ] || { echo "not found: $LDLS/rudra/down/*-pull-laptop-model"; exit 4; }
  cp "$D/Llama-3.2-1B-Instruct-Q4_K_M.gguf" models/gguf/
  tar -xzf "$D/laptop-hf.tar.gz" -C models/hf
fi
python - <<'PY'
import hashlib, json, sys
want = json.load(open("artifacts/models/BUILD_INFO-Llama-3.2-1B-Instruct.json"))["gguf_quant_sha256"]
h = hashlib.sha256()
with open("models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
print("sha256", h.hexdigest(), "OK" if h.hexdigest() == want else "DIFFERS from " + want)
sys.exit(0 if h.hexdigest() == want else 1)
PY

say "starting the worker (Ctrl+C stops it; run this script again to continue)"
exec python rudra/laptop/worker.py
