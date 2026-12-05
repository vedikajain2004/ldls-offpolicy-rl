#!/usr/bin/env bash
# One-time setup of the team folder on Param Rudra.  Nothing is installed: Python is the course's shared
# Bhaskera environment (master/env, read-only).  Run on the login node:
#
#     cd /scratch/ldls-iiitd/ldls2026/group_1
#     git clone https://github.com/vedikajain2004/ldls-offpolicy-rl rl-final && cd rl-final
#     bash rudra/bootstrap.sh [--with-3b]
#
# Login node (light): check the environment, fetch the pinned llama.cpp source (that commit only).  Then one
# laptop does the rest (Rudra is GPU-only since 5 Dec): model download, llama.cpp + sampler build, Q4_K_M GGUF, the tiny model for
# smoke tests, day-1 checks, and pruning of everything the runs do not need.  Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
WITH_3B=0
[ "${1:-}" = "--with-3b" ] && WITH_3B=1
source rudra/env.sh
[ -f slurm/site.env ] || { cp slurm/site.env.example slurm/site.env; echo "created slurm/site.env from the example"; }
case "$RL_GROUP_DIR" in
  /scratch/ldls-iiitd/ldls2026/?*) ;;
  *) [ -n "${RL_ALLOW_ANY_DIR:-}" ] || { echo "refusing: $RL_GROUP_DIR is not a team folder under /scratch/ldls-iiitd/ldls2026"; exit 1; } ;;
esac

echo "=== 1/3 the shared Python environment ($RL_PYENV)"
source slurm/job_env.sh

echo "=== 2/3 llama.cpp source (pinned commit only)"
python scripts/build_llamacpp.py --fetch-only

echo "=== 3/3 the rest (download, build, convert, checks) used to run as a CPU job."
echo "Param Rudra is GPU-only for this course since 5 Dec: build llama.cpp, the GGUF and the checks on the laptop"
echo "(rudra/laptop/run_laptop.sh); Rudra keeps only what the GPU jobs need (models/hf, the tiny model)."
