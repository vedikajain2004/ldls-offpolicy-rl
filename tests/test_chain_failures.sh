#!/usr/bin/env bash
# Jobs that die WITHOUT warning, under a fake SLURM: (1) a node failure that SLURM does not requeue, repaired by
# `submit.py --heal`; (2) a node failure that SLURM requeues (same job id restarts); (3) the partition limit
# drops to 30 s while site.env still says 40 min, with a two-step chain (prepass, then training).  The adapters
# must equal an uninterrupted run.  Each job is submitted only after its CPU smoke test passed here
# (slurm/smoke.py).  ~6 minutes (plus ~2 to make tiny round-0 data if tests/smoke_all.sh has not left any).
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VIRTUAL_ENV:?activate the venv first}"
T="${CHAIN_TEST_DIR:-/tmp/rl-chain-fail-test}"
rm -rf "$T"; mkdir -p "$T/group" "$T/group/rl-final"
tar -C "$SRC" --exclude=./third_party --exclude=./models --exclude='./data/*' --exclude='./runs/*' --exclude='./results/*' \
    --exclude=./slurm/chains --exclude=./slurm/logs --exclude=./slurm/smoke --exclude=./slurm/site.env --exclude=./gpu_budget.csv \
    -cf - . | tar -C "$T/group/rl-final" -xf -
ln -s "$SRC/third_party" "$T/group/rl-final/third_party"; ln -s "$SRC/models" "$T/group/rl-final/models"
mkdir -p "$T/group/rl-final/data/tiny"
cd "$T/group/rl-final"
cp slurm/site.env.example slurm/site.env
export RL_TINY=1 RL_VERIFIER="$PWD/tests/tiny_verifier.py" RL_ALLOW_ANY_DIR=1 RL_PYENV="$VENV"   # stands in for the shared env
if [ -f "$SRC/data/tiny/r0/prepass_base.pt" ]; then cp -r "$SRC/data/tiny/r0" data/tiny/
else                                                 # tiny round-0 data, as tests/smoke_all.sh makes it
  echo "== tiny round-0 data"
  python scripts/sample.py --split train --limit 24 --grammar --max-new 64 --round 0 \
         --out data/tiny/r0/rollouts.jsonl > /dev/null
  python -m rl.prepass --rollouts data/tiny/r0/rollouts.jsonl --out data/tiny/r0/prepass_base.pt > /dev/null 2>&1
fi
export FAKE_SLURM_DIR="$T/slurm" FAKE_LIMIT_S=600 FAKE_SIGNAL_LEAD_S=10 RL_MIN_MARGIN_S=5
export PATH="$SRC/tests/fake_slurm/bin:$PATH"
FS="python $SRC/tests/fake_slurm/fake_slurm.py"
TRAIN=(python -m rl.train --loss pg --rollouts data/tiny/r0/rollouts.jsonl --prepass data/tiny/r0/prepass_base.pt
       --groups-per-step 2 --lr 1e-3 --passes 8 --ckpt-every 3)
echo "== reference"
"${TRAIN[@]}" --out runs/tiny/ref > /dev/null 2>&1

$FS scheduler & SCHED=$!
trap 'touch "$FAKE_SLURM_DIR/STOP"; wait $SCHED 2>/dev/null || true' EXIT
last_job() { python -c "import json,glob;print(json.load(open(sorted(glob.glob('slurm/chains/$1-*.json'))[-1]))['jobs'][-1])"; }
wait_steps() { for _ in $(seq 1 600); do [ "$(cat "$1/log.jsonl" 2>/dev/null | wc -l)" -ge "$2" ] && return; sleep 0.2; done; echo "no progress"; exit 1; }
wait_all() {
  for _ in $(seq 1 600); do
    s=$(python slurm/submit.py --status)
    grep -Eq " (new|queued|running) " <<<"$s" || { echo "$s"; return; }
    sleep 2
  done; echo "timed out"; exit 1
}

PRE=(python -m rl.prepass --rollouts data/tiny/r0/rollouts.jsonl --out data/tiny/r0/prepass_again.pt)
TRN2=(python -m rl.train --loss pg --rollouts data/tiny/r0/rollouts.jsonl --prepass data/tiny/r0/prepass_again.pt
      --groups-per-step 2 --lr 1e-3 --passes 8 --ckpt-every 3 --out runs/tiny/short)
python slurm/smoke.py cmd nodefail -- "${TRAIN[@]}" --out runs/tiny/nodefail > /dev/null
python slurm/smoke.py cmd requeue -- "${TRAIN[@]}" --out runs/tiny/requeue > /dev/null
python slurm/smoke.py cmd short -- "${PRE[@]}" ::: "${TRN2[@]}" > /dev/null
echo "== (1) node failure, not requeued: --heal resubmits"
python slurm/submit.py nodefail --smoke-record slurm/smoke/passed/nodefail.json -- "${TRAIN[@]}" --out runs/tiny/nodefail
wait_steps runs/tiny/nodefail 8; J=$(last_job nodefail); $FS fail "$J"; sleep 3
python slurm/submit.py --heal
wait_all            # one at a time: three tiny trainings at once need more than 7 GB
echo "== (2) node failure, requeued by SLURM (same job id)"
python slurm/submit.py requeue --smoke-record slurm/smoke/passed/requeue.json -- "${TRAIN[@]}" --out runs/tiny/requeue
wait_steps runs/tiny/requeue 8; J=$(last_job requeue); $FS fail "$J" requeue
wait_all
echo "== (3) the partition limit drops to 30 s (site.env still says 40 min); two steps in one chain"
FAKE_PARTITION_MAX_S=30 RL_NEXT_STEP_MIN_S=8 python slurm/submit.py short \
    --smoke-record slurm/smoke/passed/short.json -- "${PRE[@]}" ::: "${TRN2[@]}"
wait_all

python - <<'P'
import glob, json, sys
from safetensors.torch import load_file
ok = True
ref = load_file("runs/tiny/ref/adapter/adapter_model.safetensors")
for name in ("nodefail", "requeue", "short"):
    c = json.load(open(glob.glob(f"slurm/chains/{name}-*.json")[0]))
    w = load_file(f"runs/tiny/{name}/adapter/adapter_model.safetensors")
    diff = max(float((ref[k] - w[k]).abs().max()) for k in ref)
    hist = [(h["rc"], h.get("state", "")) for h in c["history"]]
    steps = [json.loads(l)["step"] for l in open(f"runs/tiny/{name}/log.jsonl")]
    print(f"{name:9s} status {c['status']}  time {c['time']}  jobs {c['jobs']}  history {hist}  "
          f"adapter diff {diff}  log steps 0..{max(steps)} unique {len(steps) == len(set(steps))}")
    ok &= c["status"] == "done" and diff == 0.0 and len(steps) == len(set(steps)) and c.get("smoke") == "laptop"
c = json.load(open(glob.glob("slurm/chains/nodefail-*.json")[0]))
ok &= any(h.get("state") == "NODE_FAIL" for h in c["history"]) and len(c["jobs"]) >= 2
c = json.load(open(glob.glob("slurm/chains/requeue-*.json")[0]))
ok &= len(c["jobs"]) == 1          # SLURM restarted the same job
c = json.load(open(glob.glob("slurm/chains/short-*.json")[0]))
ok &= c["time"] == "00:00:30" and len(c["jobs"]) >= 2 and c["step"] == 2
print("FAILURE TEST:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
P
