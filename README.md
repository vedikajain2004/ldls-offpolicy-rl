# Off-policy RL with CPU sampling and GPU fine-tuning (LDLS final project)

Dense family: **meta-llama/Llama-3.2-1B-Instruct** · environment: **campus text-to-SQL (Lec27)** ·
A2 option: **(a) grammar-constrained decoding** · engine: llama.cpp `2bc46ba` (same commit as Project 1)

**Team.** Vedika Jain, project and RL lead: the CPU sampler (A1, A2) and GGUF round trip, both losses and checks
C1–C5, the laptop and GPU pipeline, training and the rounds, the analysis questions and the bonus parts · Apoorva
Chaudhary: the figures and the assembly of the report and slides · Harsh Sharma: the GPU jobs on PARAM Rudra and the GPU budget.

The loop: a laptop samples with a Q4_K_M llama.cpp model (behaviour policy **μ**), the Lec27 verifier scores, an
A100 on PARAM Rudra trains a LoRA on the bf16 model (**π_θ**) with DPO and an importance-weighted clipped policy
gradient, the adapter goes back to GGUF, and the laptop samples again. The GPU never samples, and PARAM Rudra runs
GPU jobs only (the course allows no CPU jobs there). A worker on the laptop (`rudra/laptop/worker.py`) runs the whole
plan: it samples and evaluates, sends each round's rollouts to Rudra through the helper window, submits the GPU stage
(`slurm/stages.py`) and brings the adapters back (§3). Every GPU job survives the 40-minute limit: it stops in time,
saves its state and resubmits itself.
Fine-tuning runs on the **Bhaskera Stack** (github.com/dcll-iiitd/Bhaskera): Bhaskera builds every model
(loading, LoRA targeting, QLoRA) and its AdamW trains it; the RL objective runs in our own loop on top, because
Bhaskera's RL trainer is not released yet.

**Bonus (all four built, see §8):** a third round with pass@1 against round · KTO on unpaired verifier labels
vs DPO · Llama-3.2-3B with QLoRA · an asynchronous loop with policy lag and ESS.

**Status (6 Dec).** Everything ran on 5 Dec in the setup above: the required part, all four bonus parts, the
ablations (three seeds for naive B2), an SFT baseline through Bhaskera's own trainer, a reproducibility re-run, the
two-shot calibration round, Part A and the batching sweep, then (6 Dec) two more runs of the whole pipeline (§7b).
GPU use: 377 A100-minutes in 32 jobs for the three runs (145 in 14 for run 0), plus 166 in 14 for the superseded
first run: 543 A100-minutes (9 h 03 min) in all, above the course's suggested five A100-hours. Sampling, evaluation
and the CPU checks ran on the laptop (i7-14700HX, WSL2). Results are in §7a and §8 and in
`artifacts/final/`; the report is `report/report.pdf` (source `report/report.tex`) and the talk `talk/talk.pptx`.
The weights are Meta's official files (1B revision 9213176, 3B 0cb88a4); the laptop rebuilt the GGUFs from them
byte-identically. A first run (2–5 Dec) sampled and evaluated on Rudra's CPU nodes; after the instructor ruled that
Rudra is for GPU jobs only, it was redone as described here and its results are not used (they remain in the git
history, commit `be439c2`). Before any of this, every stage ran end to end on a tiny stand-in model on CPU
(`tests/smoke_all.sh`, `tests/smoke_bonus.sh`) and the job chains under a fake SLURM (`tests/test_chain.sh`).

---

## 1. What is where

```
config.py                    every setting in one place (μ's sampler settings, engine flags, LoRA, losses, paths)
sampler/rl_sampler.cpp       Part A: C++ sampler (A1 shared prefix + seq_cp, A2 grammar, naive mode,
                             C1 rescoring, greedy + LoRA for C5, token-id check); built into llama.cpp
grammars/sql_answer.gbnf     A2 grammar for the ```sql answer block (lazy: switches on at ```sql)
env/rl_sql_env.py            the environment: Lec27 reference verifier, unchanged (+ optional few-shot prefix)
lab/                         the Lec27 lab kit (lab.zip), unchanged; calibrate.py / mine_pairs.py are used as-is
rl/losses.py                 Part B: DPO and B2 (off-policy clipped PG) + naive B2 + REINFORCE (~150 lines); KTO (bonus)
rl/policy.py                 builds π on the Bhaskera Stack (build_model, LoRA / QLoRA, its AdamW); HF fallback
rl/logprobs.py               teacher-forced per-token log-probs (fp32 head, optional grammar mask)
rl/prepass.py                GPU prepass: π_ref and π_old log-probs of stored rollouts
rl/train.py                  GPU training: --loss dpo | pg | naive | kto, round >= 2 (--init-adapter, --stale, --dpo-ref)
rl/async_train.py            bonus: asynchronous trainer (publishes policy versions, measures lag and ESS)
scripts/                     build_llamacpp, get_model, build_gguf, check_day1, sample (resumable),
                             sample_shards (N sampler processes side by side), merge_rollouts, calibrate_round,
                             export_adapter, bench_sampler (+ --g-sweep), async_sampler,
                             bhaskera_sft.py (SFT baseline through Bhaskera's own launcher and exporter),
                             stream_triad.c + bench_stream.sh (node bandwidth), manifest.py (sha256 of large files),
                             compare_checkpoints.py (the mirror vs official meta-llama files)
tests/                       C1..C5 (test_c*.py), test_kto.py, tiny model + weak verifier, smoke_all.sh, smoke_bonus.sh,
                             test_chain.sh + fake_slurm/ (time-limit chains under a fake SLURM)
eval/evaluate.py             held-out pass@1 / pass@8 (unbiased), table for the six models
analysis/report_figures.py   every required plot + results/analysis.json (numbers for the 5 questions)
slurm/                       submit.py (GPU job chains; refuses a job without a passing laptop smoke test), smoke.py (the CPU smoke test, run on the laptop), stages.py (the GPU stages
                             the laptop asks for), job.sbatch, chain.py (refuses any non-GPU job), site.env.example, job_env.sh
rudra/                       env.sh (shared Python env + every file in the team folder), gpu_stage.sh (login-node door
                             to slurm/stages.py), get_meta_llama.sh / get_3b.sh (official checkpoints, your token),
                             pack_results.sh, cleanup.sh (caches / intermediate / all), bootstrap.sh
rudra/laptop/                run_laptop.sh (sets up WSL, starts the worker), worker.py (the laptop half of the project),
                             rudra.ps1 (the helper window: runs queued scripts and copies files over your ssh login),
                             compare_gguf.py / check_hf.py (sha256 checks), laptop_bench.sh (4 Dec Part A, superseded)
rl/runctl.py                 time-limit control: stop in time, save, exit 99
gpu_budget.csv               one row per GPU job segment, written automatically (failed ones too; rows st-* are this
                             run, the others belong to the superseded first run)
artifacts/final/             this run's results, statistics, run logs, rollouts and held-out completions (§7a)
artifacts/replicates/        the two extra runs (rep1, rep2): results, statistics, run logs, rollouts (gzip) (§7b)
artifacts/models/            BUILD_INFO of the GGUFs (sha256 of the HF files, the BF16 and the Q4_K_M)
```

## 2. Decisions (and why)

| Decision | Choice | Reason |
|---|---|---|
| μ's sampling | own inverse-CDF draw from softmax(ℓ/1.0) over the full 128k vocabulary, in double | no hidden top-k/top-p/min-p; the logged log-prob is exactly the draw probability |
| Prompt | rendered once in Python with the HF chat template, **date fixed** (`26 Jul 2024`); token ids handed to llama.cpp and stored with every rollout | the Llama-3.2 template prints *today's* date otherwise, so the prompt would change daily; μ and π see identical ids |
| Shared prefix | longest common prefix of the token ids of all 252 tasks (system + schema ≈ 570 tokens) | computed rather than assumed, so a BPE merge at the boundary cannot break it |
| Engine flags | **flash attention off, f32 KV cache** (`config.ENGINE`) | with these, a token's log-prob does not depend on how it was batched (see finding 1). Project 1 also found FA off faster on your laptop |
| KV layout | one stream per sequence (default), `--kv-unified` benchmarked | unified reads the shared prefix once per step (better for bandwidth); per-stream wastes no masked attention |
| A2 grammar | lazy GBNF: free text until ```` ```sql ````, then SELECT/WITH, no `` ` `` or `;` inside, end-of-turn right after the closing fence | removes answers that could never score and cuts the rambling after the answer. Stored `behavior_logprobs` are the **masked** ones |
| Trainer mask | on by default: π is renormalised over the same allowed set as μ (mask table stored with the rollouts) | makes log(π_old/μ) a pure quantisation gap; `--trainer-mask off` is the ablation (finding 3) |
| Fine-tuning stack | **Bhaskera 3.0** `build_model` (sdpa attention, Liger off, fused-CE head off, `strategy: ddp`) + `bhaskera.trainer.optim` AdamW | the course stack; the forced settings keep π the plain bf16 model and give per-token log-probs. Bhaskera's LoRA targets (introspected) match ours: q,k,v,o,gate,up,down |
| LoRA | r=16, α=32 on q,k,v,o,gate,up,down; **bf16 base, not NF4** (1B) | π_ref is then exactly the bf16 model; NF4 would add a third policy to the gap. The 3B bonus uses QLoRA |
| B2 | ε=0.2, C=2, β=0.02, 2 passes, group-normalised A (population std), token-level normalisation over the step | the brief's defaults; `--no-std-norm` = Dr. GRPO ablation |
| DPO | β=0.1, pairs from `mine_pairs.py` (length-matched) **joined back to the stored token ids** | DPO trains on exactly the tokens μ produced, never on re-tokenised text |
| Round-1 sampler | **B2-r1 in every run**, fixed in advance | the laptop starts sampling round 1 as soon as B2-r1 is exported, before DPO-r1 is trained or evaluated, and one sampling lineage keeps the three runs comparable and the off-policy analysis (Q1, Q2) on the loss it is about. This departs from the brief's "better round-1 policy": by held-out pass@1 DPO-r1 was better in two of the three runs (§7b) |
| Round 2 | both runs start from the round-1 policy that sampled round 1; DPO reference = that policy (`--dpo-ref init`); B2 KL reference = base | iterative DPO anchored at the data-generating policy; B2's π_old is the new policy, stale round-0 data reweighted to it |
| Verifier | Lec27 reference (`lab/solutions/sql_env.py`) | passes all 21 `verifier_tests.txt`; set `RL_VERIFIER=path/to/my_env.py` to use your own Lec27 verifier |

## 3. How it runs: the laptop samples, PARAM Rudra trains (GPU only)

**PARAM Rudra** (team folder `/scratch/ldls-iiitd/ldls2026/group_1`, repository in `rl-final/`) runs GPU jobs only.
`slurm/chain.py` refuses to submit anything that is not a GPU job on the GPU partition, and `slurm/submit.py` has no
`--cpu`. **CPU smoke test before every GPU job** (the brief: no job is submitted before its CPU smoke test passes):
the laptop runs every step of a stage with `--dry-run` and `RL_TINY=1` on the tiny model (`slurm/smoke.py`, worker
task `smoke:<group>`) and records the pass in `slurm/smoke/passed/<stage>.json` (the commands and their sha256, host,
time, commit, package versions; peft, bitsandbytes and Bhaskera 3.0 as on Rudra). The record goes to Rudra with the
stage's inputs, and `slurm/stages.py` and `slurm/submit.py` refuse a job without a passing record for exactly its
commands. Every stage passes on the laptop: all 13 of run 0 and the 9 of each replicate (6 Dec,
`artifacts/final/slurm/smoke/`, `artifacts/replicates/rep*/slurm/smoke/`). **The jobs reported here (5–6 Dec)
predate this:** after the CPU partition was ruled out, each ran the same dry runs as its own first step on Rudra (the
GPU visible in run 0's nine training jobs, hidden from the 3B job on), not on the laptop before submission as the
brief asks. No result depends on it: a smoke step only stops a job that would fail before its real steps (it did so
once, for the 3B job). The login node only unpacks, submits and packs
(`rudra/gpu_stage.sh`): no compute there. `rudra/env.sh` keeps every file and cache inside the team folder; nothing
is installed (the course's shared environment `master/env` is used read-only; `slurm/site.env` holds the partition,
reservation and time limit).

**The laptop** (WSL2 Ubuntu, Python 3.14) runs everything else. Start it once, with the helper window (`rudra.ps1`)
open, the charger in and Windows set never to sleep when plugged in:
```bash
bash /mnt/c/Users/<you>/Documents/ldls/run_laptop.sh   # clones the repo into ~/ldls-laptop, venv (transformers,
                                                       # numpy, torch CPU), builds llama.cpp + our sampler, starts the worker
```
`rudra/laptop/worker.py` then works through its plan by itself, two sampler processes of 8 threads at a time, in
dependency order: sample a round → push the rollouts (tar, sha256-checked) → `gpu_stage.sh submit <group>` → poll →
pull the stage's packed outputs (adapter.gguf, logs) → sample the next round with the new adapter → evaluate. Rudra
is reached only through the helper's queue folder; nothing that comes back is executed, only unpacked. Progress:
`ldls\laptop-run\status.json` and `logs\`; results are copied to `ldls\laptop-run\export\` every 5 minutes. A failed
task is retried by creating `ldls\laptop-run\retry\<task>`; the worker pulls the repository every 10 minutes and
restarts itself when its own code changed (`UPDATE=0` turns that off). The 3B bonus waits until Meta's 3B is on both
machines: `bash rudra/get_3b.sh` on Rudra's login node and `bash ~/ldls-laptop/rl-final/rudra/get_3b.sh` in WSL (one
token, read without echo, never stored; delete it afterwards).

**GPU stages** (`python slurm/stages.py list` prints every command):

| group | stages (one chain each, in order) | what the GPU does |
|---|---|---|
| r1 | r1, r1b, r1x | prepass of round 0 → B2-r1 + export (the laptop samples round 1 with it); DPO, naive B2, KTO + figure data; Dr. GRPO, KTO variants, LoRA q,k,v,o, seeds 1–2 of B2 and naive B2, SFT through Bhaskera |
| r2 | r2, r2b | prepass of round 1 (+ round 0 as stale) under B2-r1 → B2-r2 + export; DPO-r2, B2-r2 without stale data |
| r3 | r3 | prepass of round 2 → B2-r3, DPO-r3 |
| 3b | 3b | QLoRA prepass, B2 and DPO on the laptop's 3B round 0 |
| c5, c5_3b, c5_3bq, c5_3bb | one each | C5's Hugging Face side (fp32) after the laptop's llama.cpp side (1B: Q4, Q8, BF16 bases; 3B: Q4, then Q8, then BF16) |
| async2, async | async2, async | the asynchronous trainer; it exports each policy version to GGUF for the laptop's sampler |

**Interruptions.** A GPU job is a chain (`slurm/chain.py`): at the time-limit warning the step saves its state and
exits 99, and the next segment resumes it; a job lost to a node failure is resubmitted by `submit.py --heal` (every
`gpu_stage.sh status` call runs it). `python slurm/submit.py --status` lists every chain.

**Replicates.** One run of the pipeline is one draw: the same seeds give different tokens on a different CPU (the
first run on Rudra's CPU nodes and this one on the laptop share 24% of their round-0 completions, and half of them
part by token 13), and most comparisons rest on one training run with 90–200 preference pairs. So the whole
pipeline runs twice more, each time from its own training data: rounds 1–3 with every variant and ablation, the
3B bonus and both async runs. A replicate is a clone next to the repository (`~/ldls-laptop/rl-rep<k>` on the
laptop, `group_1/rl-rep<k>` on Rudra; `rudra/make_replicate.sh <k>`, which the worker runs on both sides) with
its own `data/`, `runs/` and `results/` and a `REPLICATE` file that `config.py` reads. Replicate k changes only
the sampler seeds of the training data (round r: 1000 + r + 100000 k; the async sampler likewise); evaluation
(seed 7, the same 40 tasks), training (seed 0) and every setting are unchanged. Not repeated: the base model's
evaluation (identical), the training-seed runs of round 1 (replicate 0 has them), the checks and the benchmarks.
GPU jobs are named `st-<stage>-rep<k>` and recorded in `rl-final/gpu_budget.csv`; the laptop task names start with
`rep<k>.`, and their outputs are exported to `ldls\laptop-run\export\rep<k>\`.

**Swap reruns.** A sampling run whose `.run.json` says `"swapped": true` (the system wrote pages to swap while it ran)
has invalid timings by the project's rule and is rerun. In run 0, 29 held-out evaluations (26 of 1B, all 3 of 3B),
the round-0 sampling (zero-shot and two-shot) and C1's sample swapped. All of them ran on 5 Dec under WSL's 7.6 GB
memory limit, two samplers side by side. Part A, run alone under the same limit, did not swap, and nothing in the
replicates did: they ran with WSL at 11 GB (5 Dec 18:00 UTC until WSL restarted on 6 Dec). On 6 Dec each was rerun on
the laptop with the same command, one at a time (`scripts/rerun_swapped.py`, worker tasks `noswap.*` and
`noswap11.*`): the 26 1B evaluations under 7.6 GB (WSL had restarted with its old limit), where none swapped, and the
3B evaluations (about 4 GB per process, which still swapped at 7.6 GB), round 0 and C1's sample under 11 GB, where
none swapped either, each on its first attempt. The newer records give memory and swap-outs per attempt and when WSL
booted. Every rerun reproduced the first run's completions token for token, with the same log μ, so no number changed
(`results/rerun/*.json`, `results/3b/rerun/*.json`: tasks, identical token ids / text / log μ, both runs' swap flags
and wall times, both pass@1). That is what the sampler guarantees: one random stream per (seed, task, completion), and
numerics that do not depend on the thread count (C1); C1 itself passes again on its rerun sample (24 replayed
completions, 1,347 tokens, max |Δ| = 0). The evaluations in `artifacts/final` are the reruns (the first runs'
`.run.json` are in `data/eval/swapped/` and `data/3b/eval/swapped/`); round 0's training data is unchanged (its
reruns, `data/r0-rerun` and `data/r0-twoshot-rerun`, are identical).

**This run (5 Dec, IST).** Round 0 was sampled 11:13–11:37; round 1 trained on the GPU by 11:48 and was sampled
11:48–12:10; round 2 12:26–12:47; round 3 was trained by 13:00. The evaluations, both async runs (13:42–15:09), the 3B
bonus (17:12–19:20, after the downloads) and the quiet-machine measurements (Part A, the batching sweep, engine
accuracy, day-1 checks) followed until 21:50. GPU use (`gpu_budget.csv`, rows `st-*`):

| stage | A100 minutes | stage | A100 minutes |
|---|---|---|---|
| r1 (prepass, B2) | 6 | async2 | 25 |
| r1b (DPO, naive, KTO) | 11 | async | 22 |
| r1x (ablations, seeds, SFT) | 21 | 3b (the first try failed in its smoke step and was rerun) | 3 + 14 |
| r2 / r2b | 8 / 6 | c5 (1B) | 5 |
| r3 | 10 | c5_3b / c5_3bq / c5_3bb | 4 / 5 / 5 |
| | | **total** | **145 in 14 jobs** |

The two replicates (§7b) used 116 A100-minutes each, in 9 jobs each (r1 6, r1b 11–12, r1x 13–14, r2 8–9, r2b 6,
r3 10, 3b 13, async2 22–23, async 25; rows `st-<stage>-rep1`, `-rep2`), all of them right the first time: **377
A100-minutes in 32 jobs** for the three runs. With the superseded first run's 166 A100-minutes in 14 jobs (the rows
without `st-`), the project's GPU ledger `gpu_budget.csv` comes to **543 A100-minutes (9 h 03 min) in 46 jobs**,
above the course's suggested five A100-hours per team.

**Results to GitHub, and cleaning up.** The worker's export folder is the source of `artifacts/final/` (results,
statistics, run logs, the rollouts of rounds 0–2 and of 3B round 0, the held-out completions of the eight main
models). After the submission: `bash rudra/cleanup.sh all --yes` on Rudra; the first run's outputs are in
`group_1/old-cpu-runs-20261205` and go with it, and so do the replicates (`group_1/rl-rep1`, `rl-rep2`).

**If the shared environment changes** (it did once, on 4 Dec: `master/Bhaskera/.venv-bhaskera` → `master/env`):
`rudra/env.sh` points at the environment; `slurm/job_env.sh` checks in every job that torch, transformers, peft,
accelerate and Bhaskera import, and logs their versions. bitsandbytes for the 3B QLoRA bonus is unpacked from its
official wheel into `group_1/cache/pyextra` (17 MB, removed by `cleanup.sh`).

## 5. Rollout format
Lec27 row (`task_id, model, temperature, max_tokens, completions`) plus `token_ids`, `behavior_logprobs`
(masked μ), `rewards`, `sampler` (model file + sha256, quantisation, settings, engine flags, round, seed,
LoRA + sha256, llama.cpp commit, HF revision, chat date, shard), `prompt_ids`, `finish_reasons`,
`format_ok`, `split`, `tier`, and with the grammar also `unmasked_logprobs` and `mask_ids` (into
`<file>.masks.json`). Side files: `<file>.sampler.json` (full config), `.prompts.json`, `.run.json`
(timing, peak RSS, swap flag), `.sampler.log`.

## 6. Checks
| Check | Command | What passing means |
|---|---|---|
| day 1 | `scripts/check_day1.py` | HF forward ok, identical chat template in HF and GGUF, fixed date, llama.cpp ids == HF ids for all 252 prompts, detokenisation identical, GGUF built from this revision |
| C1 | `tests/test_c1_behavior_logprobs.py` | teacher-forced rescoring of at least 20 completions (whole groups of G, so `--limit 20` replays 24) in the sampling layout within 1e-3 of `behavior_logprobs` (bit-exact); the one-pass layout is reported too (on the real 1B it differs, finding 9) |
| C2 | `tests/test_c2_toy_bandit.py` | B2 with samples from a fixed, different μ reaches π(best) > 0.9; DPO prefers the best action |
| C3 | `tests/test_c3_dpo_reference.py` | loss = log 2 at π = π_ref; equals TRL DPOTrainer on 8 pairs within 1e-4 (tiny model on CPU: `models/tiny-hf`, built by `smoke_all.sh`) |
| C4 | `tests/test_c4_onpolicy_limit.py` | with μ = π_old = π_θ, B2's gradient equals REINFORCE-with-baseline (also: micro-batching = full batch) |
| C5 | `tests/test_c5_roundtrip.py` | greedy agreement on 20 prompts, the adapter's per-token effect in both engines, a no-adapter control, perplexity of each on the held-out gold answers; `--base-gguf bf16` repeats it on an unquantised base (finding 11). The HF side is one teacher-forced pass over llama.cpp's greedy output (same agreement numbers as a second generation, checked: 0.65 / 0.84 both ways on the tiny model); `--stage llama` / `--stage hf` split it so the 3B HF side can run on Rudra |
| KTO (bonus) | `tests/test_kto.py` | loss = mean(λ)/2 at π = π_ref; bandit prefers the best action; equals TRL KTOTrainer within 1e-4 |

**Where they ran.** Day 1, C1 and C5's llama.cpp side on the laptop; C5's Hugging Face side on Rudra's GPU; C2, C3, C4
and the KTO check on the laptop's CPU as well (6 Dec, worker task `noswap.checks`, TRL 1.19.0; C3 and KTO on the tiny
model `models/tiny-hf`, built there by `tests/make_tiny_model.py`). Their records carry `"host": "vedika"`:
`results/checks/c2_toy_bandit.json`, `c4_onpolicy_limit.json`, `results/tiny/checks/c3_dpo_reference.json`,
`kto_reference.json` (C2: B2 reaches π(best) 0.99, naive B2 0.28; C3 within 1.2e-7 of TRL; C4 max |Δ| = 0; KTO within
6e-8 of TRL). These four had first been run in the development workspace (a cloud VM); the laptop's records replace
those. The smoke tests of the reported GPU jobs ran as each job's first step on Rudra; the laptop now runs them
before submission (§3).

## 7. Where each analysis question is answered
| Question | Inputs | Output |
|---|---|---|
| 1. quantisation as off-policyness | r0 rollouts + prepass 1; `runs/r1_pg` vs `runs/r1_naive` logs; held-out naive-r1 vs pg-r1 | `fig_logratio_hist.png`, `fig_train_pg.png`, `analysis.json:q1_quantisation` |
| 2. staleness | prepass 2 (round-0 data under the round-1 policy); `runs/r2_pg` vs `runs/r2_pg_nostale` | `fig_ess_stale.png`, `analysis.json:q2_staleness` (sequence-level ESS vs per-token truncated weights), `analysis.json:ablations.q2_stale_data_round2` |
| 3. DPO vs PG data efficiency | `data/r*/round_stats.json`; `runs/sft_r1` (SFT via Bhaskera) | `analysis.json:q3_data_efficiency` (completions each loss learns from), held-out table, `ablations.sft_vs_*` |
| 4. dense family question | `results/bench_gsweep.csv` (the laptop, nothing else running), `results/bench_stream.json`, `results/bench_sampler.csv`; `runs/r1_pg_attn` vs `runs/r1_pg` | `fig_family_gsweep.png`, `fig_rollouts_per_hour.png`, `analysis.json:q4_family`, `q4_roofline_prediction`, `ablations.q4_lora_targets` |
| 5. own ablation | `runs/r1_pg_nostd` | its eval row + curves, `ablations.q5_std_norm` |
| bonus: rounds | `results/eval/{base,dpo-r*,pg-r*}.json` | `fig_pass_vs_round.png`, `analysis.json:bonus_pass_vs_round` |
| bonus: KTO vs DPO | `runs/r1_kto{,_signal,_pairs}`, `results/eval/kto*-r1.json` | `fig_train_kto.png`, held-out table, `analysis.json:bonus_kto` + `q3_data_efficiency`; §8.2 |
| bonus: 3B | `RL_MODEL=3b python analysis/report_figures.py` | everything above under `results/3b/`, compared with 1B in `results/compare_1b_3b.md` |
| bonus: async | `data/async{,2}/log.jsonl` | `fig_async_lag_ess.png`, `analysis.json:bonus_async` |

## 7a. Results (Llama-3.2-1B; 3B in §8.3)
All numbers below are run 0's (the main run) and come from `artifacts/final/` (figures: `RL_OUTPUT_ROOT=artifacts/final
python analysis/report_figures.py`, which writes `artifacts/final/results/plots/` and `analysis.json`; then
`analysis/paper_figures.py` for the report's figures and table). One run is one draw: §7b gives the same numbers as the
mean of three runs of the whole pipeline, and says which comparisons hold in all three.

**Rounds** (train split, 212 tasks × G = 8, temperature 1, grammar on), each sampled on the laptop by the previous
round's B2 policy:

| round | sampled by | mean train reward | zero-variance groups | groups with signal | DPO pairs |
|---|---|---|---|---|---|
| 0 | base | 0.106 | 64% | 77 | 88 |
| 1 | pg-r1 | 0.213 | 47% | 112 | 151 |
| 2 | pg-r2 | 0.264 | 45% | 116 | 160 |

**Held-out** (40 tasks, 10 per tier, 16 samples each, the same seed for every model; intervals are 95% bootstrap
over tasks). Rounds 2 and 3 both start from the previous B2 policy: pg-rN continues B2 on the new data (plus the
previous round's data as stale), and dpo-rN is DPO (2 passes) on the round's pairs from that same start, with the
start as reference. Tiers 3–4 stay unsolved by every 1B model (B2 round 2 gets one sample in 16 right on two tier-4
tasks); the gains are on tiers 1–2.

| model | pass@1 [95% CI] | pass@8 | tier 1 / 2 pass@1 | format ok | cut at 384 tokens |
|---|---|---|---|---|---|
| base model | 0.125 [0.06, 0.19] | 0.285 | 0.02 / 0.48 | 0.99 | 0.01 |
| DPO, round 1 | 0.253 [0.17, 0.34] | 0.497 | 0.38 / 0.63 | 0.99 | 0.01 |
| B2, round 1 | 0.173 [0.10, 0.26] | 0.373 | 0.09 / 0.60 | 0.99 | 0.01 |
| naive B2, round 1 | 0.136 [0.07, 0.20] | 0.335 | 0.06 / 0.49 | 0.99 | 0.01 |
| DPO, round 2 | 0.209 [0.12, 0.30] | 0.447 | 0.40 / 0.44 | 0.95 | 0.05 |
| B2, round 2 | 0.216 [0.14, 0.30] | 0.477 | 0.19 / 0.66 | 0.99 | 0.01 |
| DPO, round 3 | 0.300 [0.19, 0.42] | 0.475 | 0.57 / 0.62 | 0.96 | 0.04 |
| B2, round 3 | 0.234 [0.15, 0.33] | 0.458 | 0.27 / 0.67 | 0.98 | 0.02 |
| KTO, all labels | 0.231 [0.14, 0.33] | 0.429 | 0.33 / 0.59 | 0.82 | 0.18 |
| KTO, B2's data | 0.300 [0.19, 0.42] | 0.459 | 0.41 / 0.79 | 0.99 | 0.01 |
| KTO, DPO's data | 0.205 [0.13, 0.29] | 0.471 | 0.24 / 0.57 | 0.99 | 0.01 |
| SFT (Bhaskera), round 0 data | 0.205 [0.12, 0.30] | 0.415 | 0.12 / 0.69 | 0.99 | 0.01 |
| B2 without std-norm | 0.172 [0.10, 0.25] | 0.383 | 0.11 / 0.58 | 1.00 | 0.00 |
| B2, LoRA on q,k,v,o | 0.156 [0.08, 0.24] | 0.348 | 0.06 / 0.56 | 0.99 | 0.01 |
| B2 round 2, no stale data | 0.219 [0.14, 0.31] | 0.467 | 0.22 / 0.65 | 1.00 | 0.00 |
| async run 1 (16 steps/version) | 0.173 [0.11, 0.25] | 0.462 | 0.44 / 0.25 | 0.66 | 0.34 |
| async run 2 (steps from data) | 0.316 [0.21, 0.42] | 0.497 | 0.52 / 0.74 | 1.00 | 0.00 |

**Ablations** (`analysis.json:ablations`; every model is evaluated on the same 40 tasks, so differences are paired):

| comparison (b − a, paired over the 40 tasks) | b − a [95% CI] |
|---|---|
| B2 − naive B2, round 1 (seed 0) | +0.037 [+0.011, +0.067] |
| B2 round 2 with − without stale round-0 data | -0.003 [-0.017, +0.011] |
| LoRA on all 7 projections − attention only | +0.017 [+0.005, +0.034] |
| B2 with − without std-normalisation | +0.002 [-0.013, +0.016] |
| B2 − SFT (round 1) | -0.031 [-0.058, -0.008] |
| DPO − SFT (round 1) | +0.048 [+0.008, +0.092] |
| B2 − naive B2, three seeds pooled | +0.036 [+0.012, +0.063] |

Naive B2 over three seeds: 0.136 / 0.148 / 0.122 against B2's 0.173 / 0.169 / 0.172; B2 is ahead in every seed (by
0.021–0.050). **Reproducibility:** evaluating base, B2-r1, DPO-r1, naive-r1, B2-r2 and DPO-r2 again from scratch
(`-repro`) gives identical results on all 40 tasks. **Calibration:** zero-shot round 0 has 64% zero-variance groups
(above the brief's 60% line); the suggested retune, two worked examples in the shared prefix (`RL_FEWSHOT=2`,
`data/r0-twoshot`), raises the mean train reward (0.106 → 0.146) but leaves 66% of groups without variance and lowers
the base model's held-out pass@1 (0.125 → 0.073; pass@8 0.285 → 0.342), so training stays zero-shot.

**Q1 quantisation.** Round 0 under the base model: log(π_old/μ) mean −0.050, sd 0.352, mean |·| 0.147, 1.4% of
tokens beyond log C; 97% of tokens are generated under the grammar, and without the trainer mask the sd is 0.99.
Naive B2 clips 8.7% of tokens at step 0 (B2: 0) and ends with KL 0.017 against B2's 0.006.
**Q2 staleness.** Sequence-level ESS/N: round-0 data under the round-1 policy 0.068, round 1's own data 0.050, round 1
under round 2 0.040, round 2's own 0.115 (sd of log W 4.3–5.2); per-token truncated weights: ESS/N 0.94, mean w 0.985.
Stale data in round 2: 96 instead of 56 steps, no gain (table above).
**Q3 data efficiency.** Round 0: DPO uses 176 completions (88 pairs), B2 616 (77 groups), KTO all 1,696; 1,080 sit in
zero-variance groups. SFT through Bhaskera on the 179 correct completions (50 steps, 3.7 min) lands between B2 and
DPO. **Q4 architecture:** §9 finding 10 and the LoRA-target ablation above (all 7 projections: 11.3 M parameters,
40.1 GB peak, 1.22 min for 40 steps; q,k,v,o: 3.4 M, 30.3 GB, 0.92 min). **Q5:** std-normalisation changes nothing
measurable.

## 7b. Three runs of the pipeline (replicates)
Run 0 is the main run (§7a); runs 1 and 2 repeat everything from training data sampled with other seeds (§3;
`artifacts/replicates/rep1`, `rep2`): rounds 1–3 with every variant and ablation, the 3B bonus and both async runs.
Not repeated: the base model's evaluation (identical in every run), the training-seed runs of round 1 (run 0 has them),
the checks and the benchmarks. The tables come from

```bash
python analysis/replicates.py --rep artifacts/final --rep artifacts/replicates/rep1 --rep artifacts/replicates/rep2
```

(`artifacts/final/results/replicates.json` and `replicates.md`). Each cell: mean (run 0 / 1 / 2) [95% t interval over
the runs, 2 degrees of freedom]; a comparison is paired over the 40 held-out tasks within each run. The report's
Table I and Fig. 4 show the same numbers.

**What holds in all three runs:** B2 above naive B2 (+0.031 to +0.041; in run 0 also in each of three training
seeds), SFT above B2 in round 1, KTO on B2's data above B2, DPO above B2 after round 3, B2's gain from round 1 to
round 3, async run 2 above B2 round 2 and above async run 1, LoRA on all seven projections above attention only
(+0.008 to +0.020), B2 and DPO above the base model, and every off-policy diagnostic (§7a: sd of log(π_old/μ) 0.35,
1.3–1.4% of tokens above log C, per-token ESS/N 0.94, naive B2 clipping 9–11% of tokens at step 0). **What does not:**
DPO's lead over B2 in rounds 1 and 2, DPO against SFT, KTO against DPO on DPO's completions, and 3B DPO (0.31–0.50;
it ties with 3B B2 on average); stale data (−0.009) and std-normalisation (+0.001) change nothing in any run.

| model | pass@1 | pass@8 |
|---|---|---|
| base model | 0.125 (0.125) | 0.285 (0.285) |
| DPO, round 1 | 0.238 (0.253 / 0.163 / 0.298) [0.066, 0.410] | 0.480 (0.497 / 0.445 / 0.499) [0.405, 0.555] |
| B2, round 1 | 0.174 (0.173 / 0.169 / 0.181) [0.159, 0.190] | 0.386 (0.373 / 0.408 / 0.375) [0.336, 0.435] |
| naive B2, round 1 | 0.138 (0.136 / 0.128 / 0.150) [0.111, 0.166] | 0.316 (0.335 / 0.288 / 0.326) [0.254, 0.379] |
| DPO, round 2 | 0.241 (0.209 / 0.237 / 0.275) [0.159, 0.322] | 0.459 (0.447 / 0.472 / 0.458) [0.428, 0.490] |
| B2, round 2 | 0.201 (0.216 / 0.169 / 0.217) [0.132, 0.269] | 0.447 (0.477 / 0.413 / 0.452) [0.367, 0.527] |
| B2 round 2, no stale data | 0.210 (0.219 / 0.205 / 0.206) [0.191, 0.229] | 0.444 (0.467 / 0.447 / 0.417) [0.382, 0.506] |
| DPO, round 3 | 0.345 (0.300 / 0.314 / 0.422) [0.180, 0.511] | 0.482 (0.475 / 0.471 / 0.500) [0.444, 0.521] |
| B2, round 3 | 0.238 (0.234 / 0.216 / 0.264) [0.177, 0.299] | 0.467 (0.459 / 0.455 / 0.486) [0.424, 0.508] |
| KTO, all labels | 0.275 (0.231 / 0.228 / 0.366) [0.080, 0.470] | 0.462 (0.429 / 0.459 / 0.499) [0.375, 0.549] |
| KTO, B2's data | 0.347 (0.300 / 0.423 / 0.319) [0.182, 0.513] | 0.476 (0.459 / 0.500 / 0.469) [0.423, 0.529] |
| KTO, DPO's data | 0.227 (0.205 / 0.183 / 0.292) [0.083, 0.370] | 0.478 (0.471 / 0.464 / 0.498) [0.433, 0.523] |
| SFT (Bhaskera), round 0 data | 0.199 (0.205 / 0.184 / 0.208) [0.167, 0.231] | 0.403 (0.415 / 0.376 / 0.420) [0.343, 0.464] |
| B2 without std-norm | 0.173 (0.172 / 0.169 / 0.180) [0.159, 0.187] | 0.374 (0.383 / 0.363 / 0.376) [0.348, 0.400] |
| B2, LoRA on q,k,v,o | 0.159 (0.156 / 0.161 / 0.161) [0.153, 0.166] | 0.349 (0.348 / 0.355 / 0.345) [0.336, 0.363] |
| async run 1 (16 steps/version) | 0.096 (0.173 / 0.041 / 0.073) [-0.076, 0.268] | 0.313 (0.462 / 0.231 / 0.247) [-0.007, 0.634] |
| async run 2 (steps from data) | 0.314 (0.316 / 0.272 / 0.355) [0.211, 0.417] | 0.481 (0.497 / 0.456 / 0.491) [0.426, 0.537] |
| 3B base model | 0.336 (0.336) | 0.711 (0.711) |
| 3B DPO, round 1 | 0.386 (0.353 / 0.497 / 0.308) [0.141, 0.631] | 0.656 (0.708 / 0.639 / 0.620) [0.540, 0.771] |
| 3B B2, round 1 | 0.385 (0.380 / 0.395 / 0.381) [0.364, 0.407] | 0.725 (0.742 / 0.770 / 0.663) [0.587, 0.863] |

| comparison (b − a, paired over the 40 tasks) | mean (per replicate) [95% t interval] | b > a in |
|---|---|---|
| B2 − naive B2, round 1 | 0.036 (0.037 / 0.041 / 0.031) [0.025, 0.048] | 3/3 |
| DPO − B2, round 1 | 0.064 (0.080 / -0.006 / 0.117) [-0.094, 0.221] | 2/3 |
| DPO − B2, round 2 | 0.040 (-0.006 / 0.069 / 0.058) [-0.061, 0.141] | 2/3 |
| DPO − B2, round 3 | 0.107 (0.066 / 0.098 / 0.158) [-0.009, 0.223] | 3/3 |
| B2 round 2 − round 1 | 0.026 (0.042 / 0.000 / 0.036) [-0.030, 0.083] | 2/3 |
| B2 round 3 − round 1 | 0.064 (0.061 / 0.047 / 0.083) [0.019, 0.108] | 3/3 |
| DPO round 3 − round 1 | 0.107 (0.047 / 0.152 / 0.123) [-0.027, 0.242] | 3/3 |
| B2 round 2 with − without stale data | -0.009 (-0.003 / -0.036 / 0.011) [-0.069, 0.050] | 1/3 |
| LoRA on all 7 projections − attention only | 0.015 (0.017 / 0.008 / 0.020) [-0.001, 0.031] | 3/3 |
| B2 with − without std-normalisation | 0.001 (0.002 / 0.000 / 0.002) [-0.001, 0.003] | 2/3 |
| B2 − SFT (round 1) | -0.025 (-0.031 / -0.016 / -0.027) [-0.044, -0.004] | 0/3 |
| DPO − SFT (round 1) | 0.039 (0.048 / -0.022 / 0.091) [-0.102, 0.180] | 2/3 |
| KTO − DPO on DPO's completions | -0.011 (-0.048 / 0.020 / -0.006) [-0.098, 0.075] | 1/3 |
| KTO on B2's data − B2 | 0.173 (0.127 / 0.255 / 0.138) [-0.004, 0.349] | 3/3 |
| KTO on B2's data − KTO on all labels | 0.072 (0.069 / 0.195 / -0.047) [-0.229, 0.373] | 2/3 |
| async run 2 − B2 round 2 | 0.114 (0.100 / 0.103 / 0.138) [0.062, 0.165] | 3/3 |
| async run 2 − async run 1 | 0.218 (0.142 / 0.231 / 0.281) [0.043, 0.393] | 3/3 |
| B2 round 1 − base | 0.050 (0.048 / 0.044 / 0.056) [0.034, 0.065] | 3/3 |
| DPO round 1 − base | 0.113 (0.128 / 0.037 / 0.173) [-0.059, 0.285] | 3/3 |
| 3B: B2 − DPO | -0.001 (0.027 / -0.102 / 0.073) [-0.226, 0.225] | 2/3 |
| 3B: B2 − base | 0.050 (0.044 / 0.059 / 0.045) [0.028, 0.071] | 3/3 |
| 3B: DPO − base | 0.050 (0.017 / 0.161 / -0.028) [-0.195, 0.295] | 2/3 |

| round | mean train reward | zero-variance groups | groups with signal | DPO pairs |
|---|---|---|---|---|
| r0 | 0.113 (0.105 / 0.116 / 0.117) [0.097, 0.129] | 0.621 (0.637 / 0.623 / 0.604) [0.580, 0.662] | 80.3 (77 / 80 / 84) | 97.3 (88 / 106 / 98) |
| r1 | 0.215 (0.213 / 0.223 / 0.210) [0.199, 0.232] | 0.491 (0.472 / 0.524 / 0.476) [0.419, 0.562] | 108.0 (112 / 101 / 111) | 146.7 (151 / 133 / 156) |
| r2 | 0.263 (0.264 / 0.262 / 0.262) [0.260, 0.266] | 0.443 (0.453 / 0.439 / 0.439) [0.423, 0.464] | 118.0 (116 / 119 / 119) | 158.7 (160 / 157 / 159) |
| 3b/r0 | 0.418 (0.421 / 0.414 / 0.419) [0.410, 0.427] | 0.327 (0.269 / 0.358 / 0.354) [0.202, 0.452] | 142.7 (155 / 136 / 137) | 196.7 (212 / 189 / 189) |

## 8. Bonus (all four)
All four ran in the same setup: the laptop sampled and evaluated, Rudra's GPU trained (§3).

### 8.1 A third round, and held-out pass@1 against round
Round 3 trains on round 2 (sampled by B2-r2) from B2-r2: DPO 0.300, B2 0.234 in run 0 (`fig_pass_vs_round.png`; DPO
round by round 0.253 → 0.209 → 0.300, B2 0.173 → 0.216 → 0.234). Mean of three runs (§7b): DPO 0.238 → 0.241 →
0.345, B2 0.174 → 0.201 → 0.238; DPO is ahead after round 3 in every run (by 0.066–0.158), and B2's round-3 gain over
round 1 holds in every run (+0.047 to +0.083).

### 8.2 KTO on unpaired verifier labels, compared with DPO on the same rollouts
`rl/losses.py:kto_loss` (λ_D balanced to the class sizes; `tests/test_kto.py` matches TRL's KTOTrainer within 1e-4).
On exactly DPO's 176 completions KTO reaches 0.205 (DPO 0.253); on B2's 616 (the groups with signal) 0.300; with all
1,696 labels it degenerates: the 1,517 failures, mostly from all-wrong groups, are pushed to β log π/π_ref ≈ −6.7 and
18% of held-out answers run to the token limit (0.231). The data KTO is given matters more than its loss. Over three
runs (§7b): KTO on DPO's completions 0.227 against DPO's 0.238 (ahead in one run of three: no difference), on B2's
data 0.347, above B2 in every run (by 0.13–0.26), and with all labels 0.275 with 10–47% of answers cut.

### 8.3 Llama-3.2-3B-Instruct with QLoRA, within the same GPU budget
Meta's 3B (revision 0cb88a4), downloaded on both machines with `rudra/get_3b.sh`. The laptop built the Q4_K_M GGUF
(byte-identical to the one built from the same files before) and sampled round 0 in 41 minutes (one process, 16
threads, unified KV cache): mean reward 0.42, 27% zero-variance groups, 155 groups with signal, 212 pairs. One GPU job
(14 min, NF4 base via Bhaskera, gradient checkpointing) ran the QLoRA prepass, B2 and DPO; its first try failed in the
smoke step (with the GPU visible, bitsandbytes put the dry run's weights on it) and was rerun once the smoke step
hid the GPU.
Held-out pass@1: base 0.336, DPO 0.353, B2 0.380 (pass@8 0.711 / 0.708 / 0.742), now with tier-3/4 solves (B2: 0.19 /
0.05). NF4 brings π_old no closer to μ: sd of log(π_old/μ) 0.353 at round 0, as for 1B. C5 (llama.cpp side on the
laptop, HF side in fp32 on the GPU): 7/20 identical greedy outputs on the 4-bit base (7/20 without the adapter, effect
correlation 0.81), 17/20 on Q8_0 (16/20 without; the differences start at ties of at most 0.11 nats; correlation
0.96) and 20/20 on BF16 (correlation 0.997, perplexity 1.552 in both engines). The day-1 checks pass for 3B too (HF
forward in bf16, the laptop's 7.6 GB being too small for fp32).
`artifacts/final/results/compare_1b_3b.md` puts 1B and 3B side by side. Over three runs (§7b): round 0 has mean
reward 0.41–0.42 and 27–36% zero-variance groups; B2 reaches 0.385 (0.380 / 0.395 / 0.381), above the base in every
run; DPO 0.386 (0.353 / 0.497 / 0.308), above the base in two runs of three: on average 3B DPO and B2 tie
(B2 − DPO −0.001, B2 ahead in two runs).

### 8.4 An asynchronous loop: the laptop samples while the GPU trains
`scripts/async_sampler.py` samples chunks of tasks with the newest policy version it has; `rl/async_train.py` trains
a new version whenever enough unseen tasks have arrived and exports it to GGUF (`--export-gguf`). The worker moves
chunks up and versions down through the helper every minute or two (push → `gpu_stage.sh sync` → pull).
Run 1 (8-task chunks, a fixed 16 B2 steps per version, 192 steps in all): mean lag 3.4, per-token mean w falls from
0.985 at lag 0 to 0.82 at lag 6, and the late versions degenerate (chunk reward 0.02 with 41% of answers cut at
version 10); held-out 0.173 with 34% cut. Run 2 (16-task chunks, steps per version from the new data, 54 steps in
all): mean lag 2.6, mean w ≥ 0.979 at every lag, held-out **0.316**, the best single model of run 0. In an
asynchronous loop the update budget must follow the data. Both settings behave the same in all three runs (§7b): run 1
degenerates every time (mean w 0.82–0.86 at lag 6, 19–34% of held-out answers cut, pass@1 0.04–0.17); run 2 (51–54
steps) reaches 0.314 (0.316 / 0.272 / 0.355), above B2 round 2 in every run (by 0.10–0.14).

## 9. Findings while building and running it (1–7: tiny-model smoke tests; 8–11: the real model)
1. **llama.cpp's log-probs depend on how a token was batched, unless FA is off and the KV cache is f32.**
   Rescoring a completion in one forward pass and comparing it with the batched decode that sampled it gave
   max |Δ log μ| = 0.14 with FA auto, 0.014 with FA off and f16 KV, and **8e-7 with FA off and f32 KV**. The
   cause: tiny float differences between kernel paths flip the f16 rounding of cached K/V, and the error grows
   along the completion. With FA and an f16 KV cache, 42% of completions changed even though the random
   numbers were identical. So these flags are part of μ's definition.
2. **A1 does not change μ.** With the default flags, the naive sampler (G separate runs) and A1 (shared
   prefix, `seq_cp`, one batch) produce *identical* completions and bit-identical log-probs from the same
   random streams (24/24). A1 prefills about 21 tokens per task instead of 8 × 592.
3. **Masked μ vs unmasked π.** The grammar renormalises μ over the allowed set, so log μ̃ = log μ − log Z.
   If the trainer ignores the mask, log(π_old/μ̃) gets a systematic negative shift on grammar steps (forced
   tokens look "less likely" under π). On the tiny model the spread doubled (sd 0.17 → 0.35). With the stored
   mask table, the trainer applies the same mask and the ratio is again a pure quantisation gap.
4. **Grammar masks are cheap if cached.** llama.cpp's grammar check walks all 128k tokens (~50 ms per
   sequence-step). The allowed set is a pure function of the grammar's parse state, and one answer visits only
   a few states, so the sampler caches masks by state. Results are identical (verified hit-by-hit) and the
   grammar's cost fell 23× (104 s → 4.5 s on the smoke run).
5. **Truncation biases toward μ when μ is far from π_old** (C2 extra). With graded rewards and a fixed μ,
   C = 2 settles on a mixture, the V-trace fixed point; no truncation finds the best action. In the project μ
   ≈ π_old up to quantisation, so this should rarely bite. Q1's truncated fraction measures it.

6. **QLoRA breaks "ρ = 1 at step 0" slightly.** With a bf16 base, the training forward at step 0 reproduces
   the prepass's π_old exactly (ρ = 1, KL = 0). With the NF4 base (3B bonus), the tiny model already shows
   KL 2e-4 at step 0, because NF4's inference and training kernels differ. That noise floor matters when
   reading the 3B clip fractions.
7. **A2's speed depends on the model.** On the tiny model, decode is so cheap that the grammar's per-step mask
   costs more than it saves. On the 1B model, decode (~25 ms per step for 8 sequences) should dominate, and A2
   saves the post-answer tokens. `bench_sampler.py` measures it; report what it finds.
8. **llama.cpp's detokeniser edits Llama-3 text; the verifier must not see that.** `llama_detokenize` applies
   Hugging Face's old `clean_up_tokenization_spaces` rule, hard-coded for Llama-3's BPE vocabulary, so
   `the 'students'` became `the'students'` (and `x = 'a'` would become `x ='a'`). transformers 5 dropped that
   rule for BPE tokenizers. The day-1 check on the real model caught it on Rudra; the sampler now joins the
   tokens' pieces, which equals the HF decode of the same ids (80/80 completions on the tiny model).

9. **On the real 1B model, llama.cpp's log-probs depend on batch shape even with FA off and an f32 KV cache.**
   C1 on the laptop: teacher-forced replay in the sampling layout reproduces every stored log-prob exactly (24
   completions in three whole groups, 1,347 tokens, max |Δ| = 0), but rescoring each completion in one forward pass
   differs by mean 0.024, max 0.44 (20 completions, 1,141 tokens). Each setting below was sampled with that setting
   and replayed with it (`data/c1_*`, `results/checks/c1_behavior_logprobs_*.json`):

   | setting | completion tokens | replay max \|Δ\| | one-pass mean / max \|Δ\| |
   |---|---|---|---|
   | 8 threads (default) | 1,347 | 0 | 0.024 / 0.44 |
   | 1, 16, 28 threads | 1,347 (identical completions) | 0 | 0.024 / 0.44 |
   | plain AVX2 build (no -march=native) | 1,347 (identical) | 0 | 0.024 / 0.44 |
   | unified KV cache | 1,416 | 0 | 0.023 / 0.60 |
   | no weight repacking | 1,425 | 0 | 0.023 / 0.52 |
   | no grammar | 2,052 | 0 | 0.025 / 0.44 |
   | built without llamafile | 1,226 | 0 | 0.017 / 0.48 |

   Thread count and the ISA build do not change a single bit; repacking, llamafile and the KV layout change the
   numerics (other completions), but every setting reproduces itself exactly and none removes the one-pass gap. The
   likely cause is the 8-bit requantisation of activations before each quantised matmul, whose summation order
   depends on the batch shape.
   Consequences: (a) the stored μ is exact for what was sampled (replay proves it), so the importance weights are
   right; (b) μ is defined together with the batch layout (G sequences decoded together), like the engine flags of
   finding 1; (c) C1 passes on the replay layout and reports the single-pass gap.

10. **Part A on the laptop, and how far each engine path is from the model.** 10 train tasks × G = 8, max 384 new
   tokens, 3 repetitions, the same zero-shot prompt in every configuration, nothing else running (i7-14700HX, WSL2,
   8 threads; STREAM triad 28.6 GB/s at 8 threads; peak RSS ≤ 2.03 GB, no swap):

   | configuration | rollouts / h | prefill tokens / task | completion tokens | generated tokens / s |
   |---|---|---|---|---|
   | naive (G separate runs) | 923 ± 8 | 4,726 | 94 | 24 |
   | A1 (shared prefix, one batch) | 2,243 ± 14 (2.4×) | 78 | 112 | 70 |
   | A1 + A2 (grammar) | 4,332 ± 131 (4.7×) | 78 | 59 | 71 |
   | A1 + A2, unified KV cache | 5,416 ± 131 (5.9×) | 78 | 60 | 90 |

   Scored with the fp32 HF model (`scripts/engine_accuracy.py`, 24 completions per path), median |log μ − log p_HF|
   is 0.006 for one token per step, 0.018 for A1 and 0.018 for A1 with FA and an f16 KV cache (p95 0.60–0.74, which
   is Q4_K_M itself): on this CPU the batched decode sits slightly further from the model, one more reason to store
   μ while sampling rather than recompute it. **Batching (family question):** one sequence decodes at 35 tokens/s,
   the 34 tokens/s that 28.6 GB/s allows for 0.81 GB of weights, so a single stream is bandwidth-bound; G = 16 reaches
   133 tokens/s (3.4×) with a unified KV cache but only 82 (2.3×, flat after G = 4) with one stream per sequence,
   whose private copies of the 590-token prompt add 0.6 GB of reads per step; the roofline would allow 308.

11. **C5: as specified (Q4_K_M base) it fails; the conversion itself is faithful, and the greedy disagreement is
   Q4_K_M's.** llama.cpp side on the laptop, Hugging Face side (fp32 + merged adapter) on the GPU. With the Q4_K_M
   base, 0 of 20 greedy outputs agree (HF's margin where they split: median 0.41 nats), and 0 of 20 also without any
   adapter; the adapter's per-token effect on the held-out gold answers correlates 0.85 between the engines. On a
   Q8_0 base built on the laptop from the same files: 16/20 (16/20 without adapter), correlation 0.978, engine gap
   0.016 nats/token. On a BF16 base: 17/20 (20/20 without), where all three differences start at a 0.03-nat tie,
   correlation 0.998, engine gap 0.004 nats/token, perplexity on the gold answers 1.638 in both engines. So path A
   is the right conversion, and "greedy agreement" between a 4-bit sampler and a bf16 trainer measures
   quantisation, not the adapter.
12. **One run of the pipeline is one draw, and a different CPU makes a different draw.** The first run (Rudra's
   AVX-512 nodes, 12 threads) and this one (the laptop, AVX2 with VNNI, 8 threads) used the same seeds, but only 24%
   of their 1,696 round-0 completions are identical, and half of them part by token 13 (|Δ log μ| on the shared
   prefixes: median 7e-4, max 0.86): a different summation order flips one token and the completion goes elsewhere.
   With one training run on 90–200 preference pairs, held-out gaps of 0.05–0.1 between DPO, KTO and SFT came and went
   between the two runs. Hence the replicates (§3, §7b): the whole pipeline three times from different sampler seeds.
13. **`str.splitlines()` is not a JSONL reader.** It also splits at U+2028/U+2029/U+0085, and a degenerate model
   wrote U+2028 inside an SQL answer (replicate 2, async run 1's held-out evaluation): the part file was cut there
   and the evaluation stopped with a missing task. `scripts/sample.py` and `lab/tools/_common.py` now split on
   "\n" only; no earlier output was affected, since such a row stops the run rather than being dropped, and the
   rerun (resumed: the sampler's random streams are per task and completion) reproduced the first attempt's
   completions token for token.

## 10. Troubleshooting
| Symptom | Fix |
|---|---|
| `check_day1` token mismatch | the GGUF was built from another tokenizer/revision: rebuild with `build_gguf.py` from `models/hf` |
| C1 fails above 1e-3 in the replay layout | a bookkeeping bug, or the rollouts were sampled with other engine flags than the rescoring uses (`sampler.json` holds them) |
| `grammar masked every token` | the model produced a token sequence the grammar cannot continue (should not happen with this grammar); rerun with `-v` and report |
| `... completions have no prepass log-probs` | the prepass did not include that rollout file (round 2: pass both r1 and r0 files) |
| `not submitted: no CPU smoke test record` | the laptop's `smoke:<group>` task has not passed; `slurm/smoke/logs/<stage>.log` shows which dry run failed |
| a laptop task failed | `ldls\laptop-run\logs\<task>.log`; fix, then create `ldls\laptop-run\retry\<task>` |
| chain `needs-resume` | the job could not run `sbatch` on the compute node: `python slurm/submit.py --resume <chain>` from the login node |
| chain `stopped` | `MAX_SEGMENTS` reached or a segment made no progress (job log says which); fix, then `--resume` |
| a job waits forever (`DependencyNeverSatisfied`) | its upstream chain failed; `scancel` it, fix the upstream, resubmit both |
| swap warning / RSS > 4.5 GB | close other programs; lower `-G` only for timing runs, never for training rollouts |
| `the shared environment cannot import what we need` in a job log | the course's shared environment changed: see §3, *If the shared environment changes* |
| QLoRA: "requires bitsandbytes >= 0.46.1" | bitsandbytes is missing from `group_1/cache/pyextra` or older than transformers 5 accepts (§8.3) |
| async trainer idles ("waiting for more") | no new chunks with reward variance yet: check the laptop's async sampler and the helper window |
| a file appeared under `$HOME` | `rudra/env.sh` was not sourced in that shell (every job sources it); move it into `group_1/cache` |

## Smoke-test record (this environment: 2 CPU cores, no GPU, tiny model)
See `docs/smoke_test.md` for the results of `tests/smoke_all.sh` and `tests/smoke_bonus.sh`.
