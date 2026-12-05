#!/usr/bin/env bash
# Make (or check) replicate K of the whole pipeline: a clone of this repository next to it (../rl-repK) that
# shares its git objects, model files and llama.cpp, has its own data/, runs/ and results/, and a REPLICATE file
# holding K.  config.py reads that file: replicate K samples its training data with other seeds (README:
# replicates); everything else is the same code and the same settings.
#
#     bash rudra/make_replicate.sh 1     the laptop worker runs this here, and on Param Rudra through
#                                         `bash rudra/gpu_stage.sh replicate 1` (login node: git and links only)
#
# The clone's origin is the GitHub repository, so it updates itself like rl-final (git pull / gpu_stage.sh).
# Its GPU jobs record their minutes in rl-final/gpu_budget.csv (.main_repo), the one record of GPU use.
set -euo pipefail
K="${1:-}"
case "$K" in [1-9]) ;; *) echo "usage: bash rudra/make_replicate.sh <1-9>" >&2; exit 2 ;; esac
MAIN="$(cd "$(dirname "$0")/.." && pwd -P)"
[ -f "$MAIN/REPLICATE" ] && { echo "run this in the main repository, not in a replicate" >&2; exit 2; }
D="$(dirname "$MAIN")/rl-rep$K"
URL="$(git -C "$MAIN" config --get remote.origin.url)"
if [ ! -d "$D/.git" ]; then
  git clone -q --shared "$MAIN" "$D"
  git -C "$D" remote set-url origin "$URL"
  echo "made $D (shares git objects with $MAIN)"
fi
# newest code from GitHub (the same commit as rl-final when both are up to date)
if timeout 120 git -C "$D" fetch -q origin; then
  git -C "$D" checkout -q -B main origin/main
fi
echo "$K" > "$D/REPLICATE"
echo "$MAIN" > "$D/.main_repo"
ln -sfn "$MAIN/models" "$D/models"
mkdir -p "$D/third_party" "$D/inbox" "$D/outbox"
[ -e "$MAIN/third_party/llama.cpp" ] && ln -sfn "$MAIN/third_party/llama.cpp" "$D/third_party/llama.cpp"
[ -f "$MAIN/slurm/site.env" ] && ln -sfn "$MAIN/slurm/site.env" "$D/slurm/site.env"
# what the replicate's jobs and samplers read through these links (a missing one stops here, before any job)
cd "$D"
for need in lab/data/tasks.jsonl config.py; do
  [ -e "$need" ] || { echo "replicate $K: $need missing" >&2; exit 1; }
done
if [ -e "$MAIN/slurm/site.env" ]; then           # Param Rudra: what the GPU stages need
  for need in slurm/site.env models/tiny-hf/config.json models/hf/Llama-3.2-1B-Instruct/config.json \
              third_party/llama.cpp/convert_lora_to_gguf.py; do
    [ -e "$need" ] || { echo "replicate $K: $need missing" >&2; exit 1; }
  done
else                                              # the laptop: what sampling needs
  for need in models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf third_party/llama.cpp/build/bin/llama-rl-sampler; do
    [ -e "$need" ] || { echo "replicate $K: $need missing" >&2; exit 1; }
  done
fi
echo "replicate $K ready in $D at $(git log --oneline -1 | cut -c1-60)"
echo "@@REPLICATE $K ok"
