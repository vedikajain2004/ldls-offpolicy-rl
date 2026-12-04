#!/usr/bin/env bash
# Pack the small, useful part of what the runs made, so it can go to GitHub (artifacts/) and the big files can
# be deleted from Rudra later.  Writes <repo>/outbox/results-<time>.tar.gz and prints its path and size.
#   included: results/ (tables, checks, analysis json), gpu_budget.csv, job logs and chain records, per-run
#             config/summary/log/export files, per-round calibration / run statistics, eval scores
#   --with-rollouts: also the rollouts of each training round (1B rounds 0-2, 3B round 0) and their grammar masks and mined pairs,
#             and the held-out completions of the -meta evaluations (the eight models of the results table),
#             about 3 MB each compressed; the brief asks for rollout files (or their hashes, if large)
#   left out: models, adapters, async chunks, prepass log-probs (large; results/manifest.json, written by
#             scripts/manifest.py, has their sha256 and size, and they stay on Rudra until cleanup)
set -uo pipefail          # no -e: a missing folder just contributes nothing
cd "$(dirname "$0")/.."
mkdir -p outbox
out="outbox/results-$(date +%Y%m%d-%H%M%S).tar.gz"
list=$(mktemp)
{
  find results -type f 2>/dev/null
  ls gpu_budget.csv slurm/logs/cpu_jobs.csv slurm/logs/submissions.jsonl 2>/dev/null || true
  find slurm/logs -name "*.out" -size -2M 2>/dev/null
  find slurm/chains -name "*.json" 2>/dev/null
  find runs -type f \( -name config.json -o -name summary.json -o -name log.jsonl -o -name export.json \
       -o -name meta.json -o -name "*.md" \) 2>/dev/null
  find runs -path "*/c5/*.json" 2>/dev/null
  find runs -maxdepth 2 \( -name bhaskera.yaml -o -name bhaskera_train.log \) -size -2M 2>/dev/null
  ls results/bench_shared_node/* 2>/dev/null || true
  find data -type f \( -name "*.run.json" -o -name "*.sampler.json" -o -name "calibration*.json" -o -name "*stats*.json" \
       -o -name "log.jsonl" -o -name "trainer_state.json" -o -name "BUILD_INFO.json" \) -size -5M 2>/dev/null
  find data -path "*/calibration/*" -type f -size -5M 2>/dev/null
  ls models/*/BUILD_INFO*.json models/hf/*/REVISION models/hf/*/SOURCE 2>/dev/null || true
  if [ "${1:-}" = "--with-rollouts" ]; then
    ls data/r[0-9]/rollouts.jsonl data/3b/r0/rollouts.jsonl data/r[0-9]/rollouts.masks.json data/3b/r0/rollouts.masks.json data/r[0-9]/pairs_tok.jsonl data/3b/r0/pairs_tok.jsonl 2>/dev/null || true
    # held-out completions of the evaluations behind the results table (README 7a), for independent rescoring
    ls data/eval/*-meta.jsonl data/eval/*-meta.masks.json data/eval/*-meta.prompts.json 2>/dev/null || true
  fi
} | sort -u > "$list"
tar -czf "$out" -T "$list" || { echo "packing failed"; exit 1; }
rm -f "$list"
echo "$out $(du -h "$out" | cut -f1) ($(tar -tzf "$out" | wc -l) files)"
