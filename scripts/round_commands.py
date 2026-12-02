#!/usr/bin/env python3
"""Print the exact Param Rudra commands for training round N (N >= 2), so further rounds are mechanical.

Convention: data/r{N-1}/ holds the rollouts sampled by the best round-(N-1) policy; round N trains on them
(fresh), mixes in data/r{N-2}/ (stale, reweighted to the new pi_old), and starts from that best policy.
Three job chains per round (slurm/submit.py, steps separated by ':::', one queue slot each): sampling and
evaluation on CPU nodes, prepass and training on one GPU; each survives time limits and lost jobs.

    python scripts/round_commands.py --round 3 --best runs/r2_pg      # after round 2, B2 was better
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--best", required=True, help="run folder of the better round-(N-1) policy, e.g. runs/r2_pg")
    ap.add_argument("--parallel", type=int, default=4, help="sampler processes per CPU job (slurm/site.env CPU_PARALLEL)")
    a = ap.parse_args()
    N, B, P = a.round, a.best.rstrip("/"), a.parallel
    fresh, stale = f"data/r{N - 1}", f"data/r{N - 2}"
    S = "python slurm/submit.py"
    print(f"""cd /scratch/ldls-iiitd/ldls2026/group_1/rl-final && source rudra/env.sh
# ---- CPU chain: sample round-{N - 1} data with {B} (its GGUF adapter is made first), then calibrate
{S} --cpu r{N - 1}-sample -- python scripts/export_adapter.py --adapter {B}/adapter \\
  ::: python scripts/sample_shards.py --parallel {P} --split train --round {N - 1} --grammar \\
        --lora {B}/adapter.gguf --out {fresh}/rollouts.jsonl \\
  ::: python scripts/calibrate_round.py --rollouts {fresh}/rollouts.jsonl --outdir {fresh}

# ---- GPU chain, once {fresh}/rollouts.jsonl exists (its smoke test reads it): prepass {N}, DPO-r{N}, B2-r{N}
{S} r{N} -- python -m rl.prepass --rollouts {fresh}/rollouts.jsonl {stale}/rollouts.jsonl \\
        --old-adapter {B}/adapter --out {fresh}/prepass_r{N - 1}.pt \\
  ::: python -m rl.train --loss dpo --init-adapter {B}/adapter --dpo-ref init --rollouts {fresh}/rollouts.jsonl \\
        --prepass {fresh}/prepass_r{N - 1}.pt --pairs {fresh}/pairs_tok.jsonl --out runs/r{N}_dpo \\
  ::: python -m rl.train --loss pg --init-adapter {B}/adapter --rollouts {fresh}/rollouts.jsonl \\
        --stale {stale}/rollouts.jsonl --prepass {fresh}/prepass_r{N - 1}.pt --out runs/r{N}_pg

# ---- CPU chain after the GPU chain: held-out evaluation (each converts its adapter to GGUF first)
{S} --cpu r{N}-eval --after <GPU CHAIN JOB> -- python eval/evaluate.py --name dpo-r{N} --lora runs/r{N}_dpo/adapter --parallel {P} \\
  ::: python eval/evaluate.py --name pg-r{N} --lora runs/r{N}_pg/adapter --parallel {P} \\
  ::: python eval/evaluate.py --table""")


if __name__ == "__main__":
    main()
