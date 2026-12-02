# Smoke-test record

`tests/smoke_all.sh` and `tests/smoke_bonus.sh` were run, stage by stage, in the build environment: 2 CPU cores, no GPU, the **tiny** stand-in model
(Llama-3 tokenizer and Llama-3.2 chat template, 2 layers of width 256, briefly trained on train-split gold SQL),
and a weak "SQL runs" verifier (`tests/tiny_verifier.py`) so that rewards vary. **None of these numbers is a
project result.** They show that each stage runs and that each check can pass. Re-measure everything on the
real model.

Every stage ran. The figures are in `docs/smoke/plots/` and the check outputs in `docs/smoke/checks/`.

| Stage | Result on the tiny model |
|---|---|
| Day-1 checks | pass: same chat template in HF and GGUF, fixed date, 252/252 prompts tokenise identically in llama.cpp and HF, detokenisation identical, `tokenizer.ggml.pre = llama-bpe`. On the real 1B model (Rudra) this check found that `llama_detokenize` applies the old HF space clean-up to Llama-3 (`the 'students'` → `the'students'`) while transformers 5 does not; the sampler now joins token pieces instead |
| C1 | one-pass rescoring of 20 completions (783 tokens): max \|Δ\| **8.0e-7** (tolerance 1e-3); replay layout bit-exact (0.0) |
| C2 | B2 → π(best) = 0.99 with μ(best) = 0.05; DPO → 0.999; naive B2 stalls at 0.28; graded-reward extra: C = 2 settles on a mixture, no truncation → 0.999 |
| C3 | TRL 0.6596134 vs ours 0.6596133 (\|Δ\| = 1.2e-7); log 2 exactly at π = π_ref |
| C4 | gradient difference 0.0 (float64); micro-batched vs full batch 3.8e-17 |
| C5 (path A, `--lora`) | greedy exact agreement 65%, mean common prefix 82%, verifier agreement 100%; perplexity on held-out gold: HF merged 12.05 vs llama.cpp + LoRA 11.95 (base: HF 12.06 vs Q4_K_M 12.11). The tiny model is far more sensitive to Q4 than the 1B one will be |
| Fine-tuning stack | every prepass and training run built by Bhaskera (`build_model`, LoRA on q,k,v,o,gate,up,down in fp32, Bhaskera AdamW); the plain-transformers fallback gives the same step-0 loss and gradient norm |
| Sampler | naive 17.4k vs A1 29.8k rollouts/h; prefill tokens per task 4,736 vs 212; A1 completions identical to naive: 100%. A1+A2 is slower than A1 *on the tiny model* (15.2k), because its decode is so cheap that the grammar dominates; measure on the 1B model |
| Engine flags | with FA + f16 KV only 58% of completions match naive under identical random numbers (numerics change μ) |
| B2 vs naive | step-0 clip fraction 0.000 (B2, ρ = 1) vs 0.021 (naive: quantisation noise alone is clipped) |
| Round 2 | B2 mixes 32 stale completions, mean w = 0.98; iterative DPO starts at log 2 (Δ = 1.9e-9) |
| Staleness | sequence-level ESS of stale data 0.12 N; per-token truncated weights 0.98 N |
| A2 mask | trainer without the mask: sd of log(π_old/μ) 0.35 vs 0.17 with it; mean shift −0.028 on grammar steps |
| Grammar cache | 104 s → 4.5 s of grammar time on 2,163 steps; outputs identical, verified hit by hit |
| Sharding | 2 shards merged == 1 single run (identical tokens; remapped masks resolve to the same sets) |
| `slurm/submit.py` | ran the CPU smoke test (through `srun`), then `sbatch`, under a fake SLURM (`tests/fake_slurm/`) |

## Time limits (40-minute jobs on Param Rudra)

| Stage | Result |
|---|---|
| Sampling stopped mid-run (sampler killed, `USR1`, or deadline), resumed | identical tokens, log-probs, rewards and grammar masks to one uninterrupted run (12/12 tasks, 3 segments); only the task in progress is redone; throughput figures use only segments that finished |
| `sample_shards.py` (3 processes in one job), `USR1` to the wrapper | forwarded to every shard, each saved its tasks, exit 99; the rerun resumed each shard; merged result identical |
| `rl/prepass.py` stopped at 112/192 completions, resumed | identical log-probs |
| `rl/train.py` stopped at step 7/8, resumed from its checkpoint | adapter bit-identical (max diff 0.0), same losses |
| Async sampler stopped mid-chunk, resumed | the chunk identical to an uninterrupted one (same tasks, seed, policy version) |
| Async trainer stopped after publishing v1, resumed | continued at v1 with its optimizer state and the chunks it had used; v4 reached |
| `tests/test_chain.sh` (fake SLURM, 30-second limit) | sampling, prepass and training each needed 2–3 segments (training was submitted `--after` the prepass: its dependency moved to the new segment automatically); all three outputs identical to uninterrupted runs; one `gpu_budget.csv` row per GPU segment |

## Bonus stages

| Stage | Result on the tiny model |
|---|---|
| Third round | r2 data from the round-2 B2 policy; prepass over fresh r2 + stale r1 (192 completions); DPO-r3 starts at log 2; B2-r3 mixes stale data (mean w 0.999); `fig_pass_vs_round.png` drawn for rounds 0-3 |
| KTO | `test_kto.py`: equals TRL KTOTrainer within 6e-8 (z0 = 1.28, non-trivial); bandit → best action; loss = mean(λ)/2 at π = π_ref. Training on all 192 round-0 completions (4 desirable, 188 undesirable, λ_D = 10 capped) |
| 3B QLoRA path | prepass and training with `--qlora` through Bhaskera (NF4 `Linear4bit` layers, fp32 LoRA); adapter exports to GGUF (path A); C5 split into `--stage llama` / `--stage hf`, plus a dry run for `submit.py`. Note: under NF4, step 0 shows KL 2e-4 between the prepass's π_old and the training forward (NF4 kernels differ between the two paths); with bf16 it is exactly 0 |
| Async loop | sampler and trainer at the same time: 3 versions in 6 minutes; the sampler picked up v1 on its own. ESS/N by lag: 0.70 (lag 0), 0.56 (lag 1), 0.53 (lag 2); per-token mean w ≈ 1.0 at every lag. `--dry-run` publishes nothing (checked) |
