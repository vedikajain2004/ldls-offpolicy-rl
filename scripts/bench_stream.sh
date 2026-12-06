#!/usr/bin/env bash
# Memory bandwidth of the machine that samples (STREAM triad), for the dense-family roofline. On the laptop
# (rudra/laptop/worker.py runs it after the sampler benchmark):
#     bash scripts/bench_stream.sh
# Compiles scripts/stream_triad.c in the job's temporary folder (deleted with it) with the same compiler
# module the llama.cpp build used, runs it at 1, 8, 24 and all allocated threads, and writes
# results/bench_stream.json (with the CPU model, so the numbers say which machine they describe).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
T="${TMPDIR:-/tmp}/stream.$$"; mkdir -p "$T"; trap 'rm -rf "$T"' EXIT
(
  type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
  module load compiler/gcc/12.4 2>/dev/null || true
  gcc -O3 -fopenmp -march=native scripts/stream_triad.c -o "$T/stream_triad"
  # keep the OpenMP runtime with the binary, so it runs without the module
  cp "$(gcc -print-file-name=libgomp.so.1)" "$T/" 2>/dev/null || true
)
N="${SLURM_CPUS_PER_TASK:-$(nproc)}"
out=results/bench_stream.json; mkdir -p results
{
  echo "{\"host\": \"$(hostname)\", \"cpu\": \"$(lscpu | sed -n 's/^Model name: *//p' | head -1)\","
  echo " \"sockets\": \"$(lscpu | sed -n 's/^Socket(s): *//p')\", \"allocated_cpus\": $N, \"runs\": ["
  first=1
  for t in 1 8 24 "$N"; do
    [ "$t" -le "$N" ] || continue
    [ $first -eq 1 ] || echo ","
    first=0
    LD_LIBRARY_PATH="$T:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=$t OMP_PROC_BIND=spread OMP_PLACES=cores "$T/stream_triad"
  done
  echo "]}"
} > "$out"
cat "$out"
