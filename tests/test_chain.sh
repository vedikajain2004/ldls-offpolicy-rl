#!/usr/bin/env bash
# GPU job chains under a fake SLURM with a 30-second time limit: prepass and training (training submitted --after
# the prepass), each submitted only after its CPU smoke test passed here (slurm/smoke.py); training needs several
# segments, and both produce exactly what one uninterrupted run produces.  Sampling is not a chain any more (the laptop
# samples; Param Rudra is GPU-only).  Runs in a copy of the repo under $CHAIN_TEST_DIR; ~6 minutes.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VIRTUAL_ENV:?activate the venv first}"
T="${CHAIN_TEST_DIR:-/tmp/rl-chain-test}"
rm -rf "$T"; mkdir -p "$T/group"
mkdir -p "$T/group/rl-final"
tar -C "$SRC" --exclude=./third_party --exclude=./models --exclude='./data/*' --exclude='./runs/*' --exclude='./results/*' \
    --exclude=./slurm/chains --exclude=./slurm/logs --exclude=./slurm/smoke --exclude=./gpu_budget.csv -cf - . \
  | tar -C "$T/group/rl-final" -xf -
ln -s "$SRC/third_party" "$T/group/rl-final/third_party"; ln -s "$SRC/models" "$T/group/rl-final/models"
cd "$T/group/rl-final"
export RL_TINY=1 RL_VERIFIER="$PWD/tests/tiny_verifier.py" RL_ALLOW_ANY_DIR=1 RL_PYENV="$VENV"   # stands in for the shared env
export FAKE_SLURM_DIR="$T/slurm" FAKE_LIMIT_S=30 FAKE_SIGNAL_LEAD_S=10 RL_MIN_MARGIN_S=5 RL_MIN_SEGMENT_S=5
export PATH="$SRC/tests/fake_slurm/bin:$PATH"
cp slurm/site.env.example slurm/site.env
sed -i 's/^MAX_SEGMENTS=.*/MAX_SEGMENTS=12/' slurm/site.env

SAMPLE=(python scripts/sample_shards.py --parallel 2 --split train --limit 20 --grammar --max-new 64)
echo "== reference: uninterrupted runs"
"${SAMPLE[@]}" --threads-total 2 --out data/tiny/ref/rollouts.jsonl > /dev/null
python -m rl.prepass --rollouts data/tiny/ref/rollouts.jsonl --out data/tiny/ref/prepass.pt > /dev/null 2>&1
python -m rl.train --loss pg --rollouts data/tiny/ref/rollouts.jsonl --prepass data/tiny/ref/prepass.pt \
       --out runs/tiny/ref_pg --groups-per-step 2 --lr 1e-3 --passes 4 > /dev/null 2>&1

python "$SRC/tests/fake_slurm/fake_slurm.py" scheduler & SCHED=$!
trap 'touch "$FAKE_SLURM_DIR/STOP"; wait $SCHED 2>/dev/null || true' EXIT
wait_all() {
  for _ in $(seq 1 400); do
    s=$(python slurm/submit.py --status)
    if ! grep -Eq " (new|queued|running) " <<<"$s"; then echo "$s"; return; fi
    sleep 2
  done
  echo "timed out"; python slurm/submit.py --status; exit 1
}
echo "== a job without a passing smoke test is refused"
if python slurm/submit.py prepass -- python -m rl.prepass --rollouts data/tiny/ref/rollouts.jsonl \
     --out data/tiny/chain/prepass.pt 2>/dev/null; then echo "submitted without a smoke test"; exit 1; fi
echo "== chains under a ${FAKE_LIMIT_S}-second time limit"
mkdir -p data/tiny/chain && cp data/tiny/ref/rollouts.* data/tiny/chain/
PRE=(python -m rl.prepass --rollouts data/tiny/chain/rollouts.jsonl --out data/tiny/chain/prepass.pt)
TRN=(python -m rl.train --loss pg --rollouts data/tiny/chain/rollouts.jsonl --prepass data/tiny/chain/prepass.pt
     --out runs/tiny/chain_pg --groups-per-step 2 --lr 1e-3 --passes 4)
python slurm/smoke.py cmd prepass -- "${PRE[@]}" > /dev/null
python slurm/smoke.py cmd train -- "${TRN[@]}" > /dev/null
python slurm/submit.py prepass --smoke-record slurm/smoke/passed/prepass.json -- "${PRE[@]}"
P=$(python - <<'EOF'
import json, glob
print(json.load(open(sorted(glob.glob("slurm/chains/prepass-*.json"))[-1]))["jobs"][-1])
EOF
)
python slurm/submit.py train --smoke-record slurm/smoke/passed/train.json --after "$P" -- "${TRN[@]}"
wait_all

python - <<'EOF'
import glob, json, sys
import torch
from safetensors.torch import load_file
ok = True
chains = {json.load(open(p))["purpose"]: json.load(open(p)) for p in glob.glob("slurm/chains/*.json")}
for name, c in sorted(chains.items()):
    segs = len(c["history"])
    print(f"{name:8s} status {c['status']:5s} segments {segs}  rc {[h['rc'] for h in c['history']]}")
    # training must outlast the 30-second limit (resumed from its checkpoints); the prepass of 160 tiny completions
    # may finish in one segment on a fast machine
    ok &= c["status"] == "done" and (segs >= 2 or name != "train")
for name, c in sorted(chains.items()):
    print(f"{name:8s} smoke {c.get('smoke')} on {c.get('smoke_record', {}).get('host')}")
    ok &= c.get("smoke") == "laptop" and bool(c.get("smoke_record", {}).get("digest"))
pa, pb = torch.load("data/tiny/ref/prepass.pt"), torch.load("data/tiny/chain/prepass.pt")
def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{pre}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, f"{pre}/{i}")
    else:
        yield pre, x
# keys carry the rollout file id (folder/name) and meta has paths and timings: compare the log-probs only
fa = {k.replace("ref/", "X/"): v for k, v in flat(pa["lp"])}
fb = {k.replace("chain/", "X/"): v for k, v in flat(pb["lp"])}
pdiff = max((float((torch.as_tensor(fa[k]).double() - torch.as_tensor(fb[k]).double()).abs().max())
             if torch.is_tensor(fa[k]) or isinstance(fa[k], float) else float(fa[k] != fb[k])) for k in fa) if fa.keys() == fb.keys() else 1.0
print("prepass max diff:", pdiff); ok &= pdiff == 0.0
wa = load_file("runs/tiny/ref_pg/adapter/adapter_model.safetensors")
wb = load_file("runs/tiny/chain_pg/adapter/adapter_model.safetensors")
adiff = max(float((wa[k] - wb[k]).abs().max()) for k in wa)
print("adapter max diff:", adiff); ok &= adiff == 0.0
budget = open("gpu_budget.csv").read().strip().splitlines()
print(f"gpu_budget.csv: {len(budget) - 1} rows (one per GPU segment)")
print("CHAIN TEST:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
