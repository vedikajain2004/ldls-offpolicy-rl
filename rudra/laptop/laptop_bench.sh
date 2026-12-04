#!/usr/bin/env bash
# Part A on the laptop, as the brief asks: build llama.cpp + our sampler in WSL, then measure STREAM and the
# sampler benchmark (naive, A1, A1+A2, A1+A2 unified KV, A1 f16-KV FA; 10 tasks x 8 completions, 3 repetitions,
# 8 threads), the same benchmark the Rudra node ran.
#
# Run it yourself in WSL (Ubuntu), with the charger in, Windows power mode "Best performance" and other
# programs closed (Project 1's laptop rules):
#
#     bash /mnt/c/Users/<you>/Documents/ldls/laptop_bench.sh
#
# It needs the model files the Rudra helper pulled into ldls\rudra\down\*-pull-laptop-model\ (the Q4_K_M GGUF
# built from Meta's files, and its tokenizer files). It works in ~/ldls-laptop inside WSL (deleted at the end,
# unless KEEP=1) and writes the results to ldls\rudra\laptop-results\. About an hour, mostly the benchmark.
set -euo pipefail
LDLS="${LDLS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"      # the Windows ldls folder, as WSL sees it
W="${HOME}/ldls-laptop"
OUT="$LDLS/rudra/laptop-results"
REPO=https://github.com/vedikajain2004/ldls-offpolicy-rl
say() { echo; echo "== $*"; }

say "1/7 tools"
missing=""
for t in gcc g++ cmake make git python3 curl; do command -v "$t" >/dev/null || missing="$missing $t"; done
python3 -c "import venv, ensurepip" 2>/dev/null || missing="$missing python3-venv"
if [ -n "$missing" ]; then
  echo "missing:$missing"
  echo "install them once with:  sudo apt update && sudo apt install -y build-essential cmake git python3-venv curl"
  exit 3
fi
echo "ok: $(gcc --version | head -1), $(cmake --version | head -1), $(python3 --version)"

say "2/7 model files from the Rudra helper"
D=$(ls -d "$LDLS"/rudra/down/*-pull-laptop-model 2>/dev/null | tail -1 || true)
GGUF="$D/Llama-3.2-1B-Instruct-Q4_K_M.gguf"; HFT="$D/laptop-hf.tar.gz"
if [ -z "$D" ] || [ ! -f "$GGUF" ] || [ ! -f "$HFT" ]; then
  echo "not found: $LDLS/rudra/down/*-pull-laptop-model/{Llama-3.2-1B-Instruct-Q4_K_M.gguf,laptop-hf.tar.gz}"
  echo "(Claude queues that download through the Rudra helper; start the helper and wait for it)"
  exit 4
fi
ls -la "$GGUF" "$HFT"

say "3/7 repository and Python environment in $W"
mkdir -p "$W"
if [ -d "$W/rl-final/.git" ]; then git -C "$W/rl-final" pull -q --ff-only; else git clone -q --depth 1 "$REPO" "$W/rl-final"; fi
cd "$W/rl-final"; echo "commit $(git log --oneline -1)"
[ -d "$W/venv" ] || python3 -m venv "$W/venv"
# shellcheck disable=SC1091
source "$W/venv/bin/activate"
pip install -q --upgrade pip
pip install -q "transformers>=4.48" jinja2 numpy psutil

say "4/7 llama.cpp (the pinned commit) and our sampler"
python scripts/build_llamacpp.py --jobs "$(nproc)" 2>&1 | tail -5
ls -la third_party/llama.cpp/build/bin/llama-rl-sampler

say "5/7 model: the same GGUF as on Rudra (sha256 checked)"
mkdir -p models/gguf models/hf
cp "$GGUF" models/gguf/
tar -xzf "$HFT" -C models/hf
python - <<'PY'
import hashlib, json, sys
want = json.load(open("artifacts/rudra/models/gguf/BUILD_INFO-Llama-3.2-1B-Instruct.json"))["gguf_quant_sha256"]
h = hashlib.sha256()
with open("models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
print("sha256", h.hexdigest(), "OK" if h.hexdigest() == want else "DIFFERS from " + want)
sys.exit(0 if h.hexdigest() == want else 1)
PY

say "6/7 machine, STREAM triad"
mkdir -p results/laptop
python - <<'PY'
import json, os, platform, re, subprocess
cpu = re.search(r"Model name:\s*(.+)", subprocess.run(["lscpu"], capture_output=True, text=True).stdout)
mem = int(re.search(r"MemTotal:\s*(\d+)", open("/proc/meminfo").read()).group(1)) / 2**20
info = {"cpu": cpu.group(1).strip() if cpu else None, "logical_cpus_in_wsl": os.cpu_count(), "mem_gb_in_wsl": round(mem, 1),
        "kernel": platform.release(), "wsl": "microsoft" in platform.release().lower(),
        "gcc": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "threads_used": 8}
json.dump(info, open("results/laptop/machine.json", "w"), indent=1); print(info)
PY
bash scripts/bench_stream.sh
mv results/bench_stream.json results/laptop/bench_stream.json
cat results/laptop/bench_stream.json

say "7/7 sampler benchmark (about 45 minutes)"
RL_THREADS=8 python scripts/bench_sampler.py --limit 10 --reps 3
mv results/bench_sampler.csv results/laptop/bench_sampler.csv
mkdir -p results/laptop/runs && cp data/bench/*.run.json results/laptop/runs/

say "results -> $OUT"
mkdir -p "$OUT"; cp -r results/laptop/. "$OUT/"
date -Iseconds > "$OUT/DONE"
ls -la "$OUT"
if [ "${KEEP:-0}" != 1 ]; then cd "$HOME" && rm -rf "$W"; echo "removed $W"; fi
echo "Done. Tell Claude the laptop benchmark has finished."
