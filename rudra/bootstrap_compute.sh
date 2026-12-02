#!/usr/bin/env bash
# Compute half of rudra/bootstrap.sh, run as a CPU job chain (slurm/job.sbatch has sourced the environment).
# Every step skips work that is already done, so a stopped or killed job just continues.  $1 = 1: also 3B.
set -euo pipefail
cd "$(dirname "$0")/.."
J="${SLURM_CPUS_PER_TASK:-8}"
echo "bootstrap on $(hostname), $J cores:$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"

# 1. model (compute nodes reach Hugging Face; the ungated unsloth mirror needs no token on the shared account)
if [ ! -f models/hf/Llama-3.2-1B-Instruct/config.json ]; then
  HF_HUB_OFFLINE=0 python scripts/get_model.py --repo unsloth/Llama-3.2-1B-Instruct
fi
if [ "${1:-0}" = 1 ] && [ ! -f models/hf/Llama-3.2-3B-Instruct/config.json ]; then
  HF_HUB_OFFLINE=0 RL_MODEL=3b python scripts/get_model.py --repo unsloth/Llama-3.2-3B-Instruct
fi
rm -rf "$HF_HOME"                      # download cache: the files are in models/hf now

# 2. llama.cpp + our sampler, with a C++17 compiler newer than the system's gcc 8 (only inside this subshell:
#    the binaries link its C++ runtime statically, and the steps below run them without the module, like jobs do)
BIN=third_party/llama.cpp/build/bin
selfcontained() { [ -x "$1" ] && ! ldd "$1" 2>&1 | grep -qE "not found|libllama|libggml"; }
if ! selfcontained $BIN/llama-rl-sampler || ! selfcontained $BIN/llama-quantize; then
  [ -d third_party/llama.cpp/build ] && rm -rf third_party/llama.cpp/build     # an older shared-library build
  (
  type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
  if module load compiler/gcc/12.4 2>/dev/null; then export CC=gcc CXX=g++; fi
  echo "compiler: $(g++ --version | head -1)"
  # compute nodes have no cmake (and maybe no make); ninja comes with the shared Python environment
  # compute nodes cannot reach PyPI or GitHub's release downloads: the official CMake wheel is copied to
  # group_1/cache/ beforehand (from a laptop), unpacked into this job's temp folder, and deleted after the build
  if ! command -v cmake >/dev/null; then
    whl=$(ls "$RL_CACHE"/cmake-*-manylinux*.whl 2>/dev/null | head -1)
    [ -n "$whl" ] || { echo "no cmake here: copy a cmake manylinux wheel to $RL_CACHE (README R3)"; exit 1; }
    python -m zipfile -e "$whl" "$TMPDIR/cmakewhl" && chmod +x "$TMPDIR/cmakewhl/cmake/data/bin/"*
    export PATH="$TMPDIR/cmakewhl/cmake/data/bin:$PATH"
  fi
  command -v make >/dev/null || export CMAKE_GENERATOR=Ninja
  echo "cmake: $(cmake --version | head -1), generator: ${CMAKE_GENERATOR:-Unix Makefiles}"
  python scripts/build_llamacpp.py --no-clone --jobs "$J"
) fi
for b in llama-rl-sampler llama-quantize; do         # must run in a plain job environment
  selfcontained $BIN/$b || { ldd $BIN/$b; exit 1; }
done
$BIN/llama-rl-sampler --help 2>&1 | head -2
echo "sampler runs without the compiler module"

# 3. GGUF (Q4_K_M; the BF16 intermediate is deleted)
[ -f models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf ] || python scripts/build_gguf.py
if [ "${1:-0}" = 1 ]; then
  [ -f models/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf ] || RL_MODEL=3b python scripts/build_gguf.py
fi

# 4. tiny model: every GPU job's CPU smoke test runs its command on it first (slurm/submit.py)
[ -f models/tiny-hf/config.json ] || python tests/make_tiny_model.py --out models/tiny-hf --sft-steps 300
[ -f models/tiny/tiny-Q4_K_M.gguf ] || RL_TINY=1 python scripts/build_gguf.py

# 5. checks: HF and GGUF agree on chat template and token ids
python scripts/check_day1.py

# 6. keep only what the runs use from llama.cpp: binaries, the two convert scripts and gguf-py
python scripts/build_llamacpp.py --prune
rm -f "$RL_CACHE"/cmake-*.whl
du -sh models third_party 2>/dev/null
echo "bootstrap done"
