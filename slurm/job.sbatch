#!/bin/bash
# One segment of a job chain on Param Rudra (CPU or GPU).  Never sbatch this by hand: use slurm/submit.py,
# which puts the partition, time, cores, ... on the sbatch command line and passes the chain file as $1.
#
# Time limits: SLURM sends USR1 three minutes before the limit (below) and the job knows its end time
# (RL_DEADLINE).  Our programs then save their state and exit 99; slurm/chain.py resubmits the same command,
# which continues from the saved state, and moves any job waiting on this one (--after) onto the new segment.
# A node failure makes SLURM requeue the job (same id, SLURM_RESTART_COUNT > 0); it resumes like any segment.
# If the job is lost anyway, `python slurm/submit.py --heal` (run automatically by every submit.py call)
# resubmits the chain.  submit.py overrides the warning time to suit the time limit (10-min jobs: 90 s).
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/%x.%j.out
#SBATCH --open-mode=append

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CHAIN="$1"
START=$(date +%s)
source rudra/env.sh                      # sets RL_PY (the shared environment's python; the system one is 3.6)
if ! source slurm/job_env.sh; then
  [ -x "$RL_PY" ] && "$RL_PY" slurm/chain.py end "$CHAIN" 2 "$START"
  exit 2
fi
# this job's temporary files and progress report, removed when it ends (nothing is left lying around)
export TMPDIR="$RL_CACHE/tmp/job-${SLURM_JOB_ID:-$$}" RL_PROGRESS_FILE="$RL_CACHE/tmp/progress-${SLURM_JOB_ID:-$$}"
export TMP="$TMPDIR" TEMP="$TMPDIR" RAY_TMPDIR="$TMPDIR"
mkdir -p "$TMPDIR"; rm -f "$RL_PROGRESS_FILE"
trap 'rm -rf "$TMPDIR" "$RL_PROGRESS_FILE"' EXIT
"$RL_PY" slurm/chain.py begin "$CHAIN"

LEFT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)
export RL_DEADLINE=$("$RL_PY" slurm/chain.py deadline "$CHAIN" "$START" "$LEFT")
echo "== job ${SLURM_JOB_ID:-local} on ${SLURMD_NODENAME:-$(hostname)} (restart ${SLURM_RESTART_COUNT:-0}): $("$RL_PY" slurm/chain.py describe "$CHAIN")"
echo "== deadline $(date -d "@$RL_DEADLINE" '+%F %T' 2>/dev/null || echo "$RL_DEADLINE") (squeue time left: ${LEFT:-?})"
command -v nvidia-smi >/dev/null && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

child=""; warned=0; cancelled=0
forward() { [ -n "$child" ] && kill -s "$1" "$child" 2>/dev/null; }
on_term() {   # SLURM's TERM at the hard limit is "stop and resume later"; a TERM long before it is `scancel`
  if [ "$warned" = 1 ] || [ "$(date +%s)" -ge $(( ${RL_DEADLINE:-0} - 150 )) ]; then warned=1
  else cancelled=1; echo "== cancelled (scancel): the chain stops here; --resume continues it"; fi
  forward TERM
}
trap 'warned=1; echo "== got USR1 (time limit near): asking the program to save and stop"; forward USR1' USR1
trap on_term TERM
rc=0
while :; do                      # the chain's steps in order; each one skips work that is already done
  RL_CMD=$("$RL_PY" slurm/chain.py cmd "$CHAIN")
  [ -z "$RL_CMD" ] && { rc=0; break; }
  echo "+ $RL_CMD"
  bash -c "exec $RL_CMD" &
  child=$!
  while :; do                    # a trapped signal interrupts `wait`; keep waiting until the program has exited
    wait "$child"; rc=$?
    kill -0 "$child" 2>/dev/null || break
  done
  child=""
  # killed by the warning or SLURM's TERM before it could install its handler (e.g. still loading the model):
  # its last saved state is intact, so this is "stopped early", not a failure
  if [ "$warned" = 1 ] && { [ "$rc" -eq 138 ] || [ "$rc" -eq 143 ] || [ "$rc" -eq 137 ]; }; then rc=99; fi
  [ "$cancelled" = 1 ] && { rc=130; break; }
  [ "$rc" -ne 0 ] && break
  "$RL_PY" slurm/chain.py step-done "$CHAIN" "$warned" || { rc=99; break; }
done
echo "== exit $rc after $(( ($(date +%s) - START) / 60 )) min"
"$RL_PY" slurm/chain.py end "$CHAIN" "$rc" "$START"
exit "$rc"
