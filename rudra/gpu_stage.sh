#!/usr/bin/env bash
# The laptop's door to Param Rudra's GPU stages (slurm/stages.py).  The laptop worker (rudra/laptop/worker.py)
# queues one-line helper scripts that run this on the LOGIN node:
#
#     bash rudra/gpu_stage.sh submit <group> [sha256]   unpack inbox/<group>-in.tar, submit the group's GPU chains
#     bash rudra/gpu_stage.sh status [stage ...]        @@STAGE lines; finished stages are packed into outbox/
#     bash rudra/gpu_stage.sh sync <async-run>          async loop: unpack chunk tars, report the newest version
#     bash rudra/gpu_stage.sh replicate <k>             make ../rl-rep<k> (rudra/make_replicate.sh); replicate k
#                                                       then runs `bash rudra/gpu_stage.sh ...` in that folder
#
# Only light work happens here (git, tar, sbatch, squeue).  Param Rudra is GPU-only for this course: every job
# submitted from here is a GPU job (slurm/chain.py refuses anything else).
set -uo pipefail
cd "$(dirname "$0")/.."
# newest code first, unless a job changed a tracked file (gpu_budget.csv: rows appended by the jobs)
timeout 60 git fetch -q origin 2>/dev/null && { timeout 60 git merge -q --ff-only origin/main 2>/dev/null \
  || echo "(git: could not fast-forward; using $(git log --oneline -1 | cut -c1-7))"; }
if [ "${1:-}" = replicate ]; then exec bash rudra/make_replicate.sh "${2:-}"; fi
# shellcheck disable=SC1091
source rudra/env.sh >/dev/null 2>&1
mkdir -p inbox outbox slurm/stages
exec "$RL_PY" slurm/stages.py "$@"
