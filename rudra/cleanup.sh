#!/usr/bin/env bash
# Clean up after ourselves on Param Rudra (a shared, crowded machine).  Without --yes it only shows what it
# would delete and how big it is.
#
#   bash rudra/cleanup.sh caches        [--yes]   caches, temp files, smoke-test outputs, __pycache__: any time
#   bash rudra/cleanup.sh intermediate  [--yes]   also files no later step reads: prepass log-probs whose
#                                                 trainings are all finished, evaluation completions whose
#                                                 scores are computed, finished checkpoints
#   bash rudra/cleanup.sh all           [--yes]   end of project, after rudra/pack_results.sh went to GitHub:
#                                                 everything the runs made, models, llama.cpp, caches.  Only the
#                                                 git checkout stays (delete rl-final/ itself to leave nothing);
#                                                 the replicates (rl-rep1, rl-rep2) go completely
set -uo pipefail
cd "$(dirname "$0")/.."
LEVEL="${1:-caches}"; YES=0; [ "${2:-}" = "--yes" ] && YES=1
source rudra/env.sh >/dev/null 2>&1 || true
G="${RL_GROUP_DIR:-$(dirname "$PWD")}"
targets=()
add() { for p in "$@"; do [ -e "$p" ] && targets+=("$p"); done; }

# level 1: caches (the unpacked bitsandbytes in cache/pyextra and the CMake wheel are kept until later levels:
# they came from a laptop, so recreating them is slow)
while IFS= read -r p; do add "$p"; done < <(find "$G/cache" -mindepth 1 -maxdepth 1 ! -name pyextra ! -name "cmake-*.whl" 2>/dev/null)
add slurm/smoke tests/.smoke_*
while IFS= read -r d; do add "$d"; done < <(find . -name __pycache__ -type d 2>/dev/null)

if [ "$LEVEL" = intermediate ] || [ "$LEVEL" = all ]; then
  # prepass files that no unfinished training still needs
  while IFS= read -r f; do add "$f"; done < <(python - <<'EOF'
import glob, json, os
need = {}
for cfg in glob.glob("runs/**/config.json", recursive=True):
    run = os.path.dirname(cfg)
    try:
        c = json.load(open(cfg))
    except Exception:
        continue
    for k in ("prepass",):
        for p in ([c.get(k)] if isinstance(c.get(k), str) else c.get(k) or []):
            need.setdefault(os.path.normpath(p), []).append(os.path.exists(os.path.join(run, "DONE")))
for p in glob.glob("data/**/prepass*.pt", recursive=True):
    users = need.get(os.path.normpath(p), [])
    if users and all(users):
        print(p)
EOF
)
  # evaluation completions whose pass@k is computed (results/eval/<name>.json keeps the numbers)
  for f in data/eval/*.jsonl data/*/eval/*.jsonl; do
    [ -e "$f" ] || continue
    name=$(basename "$f" .jsonl); dir=$(dirname "$f")
    res=$(ls results/eval/"$name".json results/*/eval/"$name".json 2>/dev/null | head -1)
    [ -n "$res" ] && add "$f" "$dir/$name.masks.json" "$dir/$name.prompts.json"
  done
  while IFS= read -r d; do add "$d"; done < <(find runs -name ckpt -type d 2>/dev/null)
  # bonus 3B: its checkpoint and GGUF once its results exist (bootstrap.sh --with-3b downloads them again in ~4 min)
  if [ -f results/3b/eval/pg-r1.json ] && [ -f results/3b/eval/dpo-r1.json ] && ls results/3b/checks/c5_roundtrip_*.json >/dev/null 2>&1; then
    add models/hf/Llama-3.2-3B-Instruct models/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf models/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf.sha256
  fi
  # finished asynchronous runs (their STOP file exists): the optimizer state the trainer would resume from
  for r in data/async*; do
    [ -e "$r/STOP" ] || continue
    while IFS= read -r p; do add "$p"; done < <(find "$r/policies" -name optimizer.pt 2>/dev/null)
  done
  # the llama.cpp source and build files (the binaries, convert scripts and gguf-py stay) and the CMake wheel;
  # after this, a change to sampler/ needs `bash rudra/bootstrap.sh` again (it re-fetches the source)
  add "$G"/cache/cmake-*.whl
  if [ -d third_party/llama.cpp/src ]; then
    while IFS= read -r p; do add "$p"; done < <(find third_party/llama.cpp -mindepth 1 -maxdepth 1 \
        ! -name build ! -name convert_hf_to_gguf.py ! -name convert_lora_to_gguf.py ! -name conversion \
        ! -name gguf-py ! -name LICENSE ! -name FETCHED_COMMIT ! -name PRUNED_FROM_COMMIT)
    while IFS= read -r p; do add "$p"; done < <(find third_party/llama.cpp/build -mindepth 1 -maxdepth 1 ! -name bin 2>/dev/null)
  fi
fi

if [ "$LEVEL" = all ]; then
  ls outbox/*.tar.gz >/dev/null 2>&1 && echo "note: outbox/ still has packed results; make sure they reached GitHub"
  add "$G/cache" models data runs results gpu_budget.csv slurm/logs slurm/chains slurm/stages slurm/site.env outbox inbox \
      third_party/llama.cpp
  while IFS= read -r d; do add "$d"; done < <(find "$G" -mindepth 1 -maxdepth 1 -name "old-cpu-runs-*" 2>/dev/null)   # first run
  [ -f REPLICATE ] || while IFS= read -r d; do add "$d"; done < <(find "$G" -mindepth 1 -maxdepth 1 -name "rl-rep[0-9]" 2>/dev/null)   # replicates
fi

[ ${#targets[@]} -eq 0 ] && { echo "nothing to delete at level '$LEVEL'"; exit 0; }
du -shc "${targets[@]}" 2>/dev/null | sort -h | tail -25
if [ "$YES" = 1 ]; then
  rm -rf -- "${targets[@]}"
  echo "deleted (level $LEVEL)"
else
  echo "(dry run: add --yes to delete these)"
fi
