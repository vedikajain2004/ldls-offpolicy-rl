#!/usr/bin/env bash
# Bonus stages on the tiny model, CPU only (run after tests/smoke_all.sh, which leaves rounds 0-2 behind).
#   KTO vs DPO on round-0 data · a third round · the QLoRA path of the 3B bonus · the asynchronous loop
set -euo pipefail
cd "$(dirname "$0")/.."
export RL_TINY=1 RL_VERIFIER="$PWD/tests/tiny_verifier.py" RL_THREADS="${RL_THREADS:-4}"
D=data/tiny; R=runs/tiny; PY="${PYTHON:-python}"

# --- KTO on unpaired verifier labels, same round-0 rollouts as DPO-r1
$PY tests/test_kto.py
$PY -m rl.train --loss kto --rollouts $D/r0/rollouts.jsonl --prepass $D/r0/prepass_base.pt --out $R/r1_kto --kto-per-step 32 --lr 1e-3
$PY scripts/export_adapter.py --adapter $R/r1_kto/adapter
$PY eval/evaluate.py --name kto-r1 --limit 4 -G 8 --lora $R/r1_kto/adapter.gguf

# --- third round: data from the round-2 B2 policy, fresh r2 + stale r1
$PY scripts/sample.py --split train --limit 16 --grammar --max-new 64 --round 2 --lora $R/r2_pg/adapter.gguf --out $D/r2/rollouts.jsonl
$PY scripts/calibrate_round.py --rollouts $D/r2/rollouts.jsonl --outdir $D/r2
$PY -m rl.prepass --rollouts $D/r2/rollouts.jsonl $D/r1/rollouts.jsonl --old-adapter $R/r2_pg/adapter --out $D/r2/prepass_r2.pt
$PY -m rl.train --loss dpo --init-adapter $R/r2_pg/adapter --dpo-ref init --rollouts $D/r2/rollouts.jsonl \
    --prepass $D/r2/prepass_r2.pt --pairs $D/r2/pairs_tok.jsonl --out $R/r3_dpo --pairs-per-step 2 --lr 1e-3
$PY -m rl.train --loss pg --init-adapter $R/r2_pg/adapter --rollouts $D/r2/rollouts.jsonl --stale $D/r1/rollouts.jsonl \
    --prepass $D/r2/prepass_r2.pt --out $R/r3_pg --groups-per-step 2 --lr 1e-3
for n in dpo pg; do $PY scripts/export_adapter.py --adapter $R/r3_$n/adapter; done
$PY eval/evaluate.py --name dpo-r3 --limit 4 -G 8 --lora $R/r3_dpo/adapter.gguf
$PY eval/evaluate.py --name pg-r3  --limit 4 -G 8 --lora $R/r3_pg/adapter.gguf
$PY eval/evaluate.py --table

# --- QLoRA path of the 3B bonus (NF4 base through Bhaskera; bitsandbytes on CPU here)
$PY -m rl.prepass --qlora --rollouts $D/r0/rollouts.jsonl --out $D/r0/prepass_qlora.pt
$PY -m rl.train --qlora --loss pg --rollouts $D/r0/rollouts.jsonl --prepass $D/r0/prepass_qlora.pt --out $R/r1_pg_qlora \
    --groups-per-step 2 --lr 1e-3 --passes 1
$PY scripts/export_adapter.py --adapter $R/r1_pg_qlora/adapter
$PY tests/test_c5_roundtrip.py --adapter $R/r1_pg_qlora/adapter --gguf-adapter $R/r1_pg_qlora/adapter.gguf --max-new 64 --stage llama
$PY tests/test_c5_roundtrip.py --adapter $R/r1_pg_qlora/adapter --max-new 64 --stage hf

# --- asynchronous loop: sampler and trainer at the same time, sharing data/tiny/async
rm -rf $D/async
RL_THREADS=1 $PY scripts/async_sampler.py --root $D/async --chunk-tasks 4 --max-new 48 --max-chunks 10 > $D/async_sampler.log 2>&1 &
SAMPLER=$!
sleep 40
OMP_NUM_THREADS=1 $PY -m rl.async_train --root $D/async --time-budget-min 6 --min-new-tasks 4 --steps 3 --groups-per-step 2 \
    --window-tasks 16 --lr 1e-3
wait $SAMPLER || true
cat $D/async_sampler.log

$PY analysis/report_figures.py --root $D --runs $R
echo "SMOKE TEST (BONUS): ALL STAGES RAN"
