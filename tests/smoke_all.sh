#!/usr/bin/env bash
# The whole loop on the tiny model, CPU only, ~10 minutes.  Run it after setup and before any real run.
# Uses a weak "SQL runs" verifier so the tiny model gets reward variance (tests/tiny_verifier.py).
set -euo pipefail
cd "$(dirname "$0")/.."
export RL_TINY=1 RL_VERIFIER="$PWD/tests/tiny_verifier.py" RL_THREADS="${RL_THREADS:-4}"
D=data/tiny; R=runs/tiny
rm -rf data/tiny runs/tiny results/tiny          # start clean (the tiny model in models/ is kept)
[ -d models/tiny-hf ] || python tests/make_tiny_model.py --out models/tiny-hf --sft-steps 300
[ -f models/tiny/tiny-Q4_K_M.gguf ] || python scripts/build_gguf.py
python scripts/check_day1.py
python -m pytest -q tests/test_c2_toy_bandit.py tests/test_c3_dpo_reference.py tests/test_c4_onpolicy_limit.py
python scripts/sample.py --split train --limit 24 --grammar --max-new 64 --round 0 --out $D/r0/rollouts.jsonl
python tests/test_c1_behavior_logprobs.py --rollouts $D/r0/rollouts.jsonl --model models/tiny/tiny-Q4_K_M.gguf
python scripts/calibrate_round.py --rollouts $D/r0/rollouts.jsonl --outdir $D/r0
python -m rl.prepass --rollouts $D/r0/rollouts.jsonl --out $D/r0/prepass_base.pt
for L in dpo pg naive; do
  python -m rl.train --loss $L --rollouts $D/r0/rollouts.jsonl --prepass $D/r0/prepass_base.pt \
         --pairs $D/r0/pairs_tok.jsonl --out $R/r1_$L --groups-per-step 2 --pairs-per-step 2 --lr 1e-3
  python scripts/export_adapter.py --adapter $R/r1_$L/adapter
done
python tests/test_c5_roundtrip.py --adapter $R/r1_pg/adapter --gguf-adapter $R/r1_pg/adapter.gguf --max-new 64
python scripts/sample.py --split train --limit 8 --grammar --max-new 64 --round 1 --lora $R/r1_pg/adapter.gguf --out $D/r1/rollouts.jsonl
python scripts/calibrate_round.py --rollouts $D/r1/rollouts.jsonl --outdir $D/r1
python -m rl.prepass --rollouts $D/r1/rollouts.jsonl $D/r0/rollouts.jsonl --old-adapter $R/r1_pg/adapter --out $D/r1/prepass_r1.pt
python -m rl.train --loss pg --init-adapter $R/r1_pg/adapter --rollouts $D/r1/rollouts.jsonl --stale $D/r0/rollouts.jsonl \
       --prepass $D/r1/prepass_r1.pt --out $R/r2_pg --groups-per-step 2 --lr 1e-3
python -m rl.train --loss dpo --init-adapter $R/r1_pg/adapter --dpo-ref init --rollouts $D/r1/rollouts.jsonl \
       --prepass $D/r1/prepass_r1.pt --pairs $D/r1/pairs_tok.jsonl --out $R/r2_dpo --pairs-per-step 2 --lr 1e-3
for n in pg dpo; do python scripts/export_adapter.py --adapter $R/r2_$n/adapter; done
python eval/evaluate.py --name base --limit 4 -G 8
for n in dpo-r1 pg-r1 naive-r1 dpo-r2 pg-r2; do
  r=${n#*-}; l=${n%-*}; python eval/evaluate.py --name $n --limit 4 -G 8 --lora $R/${r}_${l}/adapter.gguf
done
python eval/evaluate.py --table
python scripts/bench_sampler.py --limit 3 --max-new 64
python analysis/report_figures.py --root $D --runs $R
echo "SMOKE TEST: ALL STAGES RAN"
