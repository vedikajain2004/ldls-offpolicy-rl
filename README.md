# Off-policy RL with CPU sampling and GPU fine-tuning (LDLS final project)

Dense family: **meta-llama/Llama-3.2-1B-Instruct** · environment: **campus text-to-SQL (Lec27)** ·
A2 option: **(a) grammar-constrained decoding** · engine: llama.cpp `2bc46ba` (same commit as Project 1)

**Team.** Vedika Jain, project and RL lead: the CPU sampler (A1, A2) and GGUF round trip, both losses and checks
C1–C5, training and the rounds, the analysis questions and the bonus parts · Apoorva Chaudhary: the figures, the
check of our checkpoint against Meta's official release, and the assembly of the report and slides · Harsh Sharma:
the evaluation and benchmark runs on PARAM Rudra and the GPU budget.

The loop: a Param Rudra CPU node samples with a Q4_K_M llama.cpp model (behaviour policy **μ**), the Lec27
verifier scores, an A100 trains a LoRA on the bf16 model (**π_θ**) with DPO and an importance-weighted clipped
policy gradient, the adapter goes back to GGUF, and the CPU node samples again. The GPU never samples. Every
job survives the 40-minute limit: it stops in time, saves its state and resubmits itself (§3, R4).
Fine-tuning runs on the **Bhaskera Stack** (github.com/dcll-iiitd/Bhaskera): Bhaskera builds every model
(loading, LoRA targeting, QLoRA) and its AdamW trains it; the RL objective runs in our own loop on top, because
Bhaskera's RL trainer is not released yet.

**Bonus (all four built, see §8):** a third round with pass@1 against round · KTO on unpaired verifier labels
vs DPO · Llama-3.2-3B with QLoRA · an asynchronous loop with policy lag and ESS.

**Status (5 Dec).** The required part, all four bonus parts, the analysis ablations, an SFT baseline through
Bhaskera's own trainer, a reproducibility re-run and the batching sweep for the family question all ran on Param
Rudra: training in 166 A100-minutes, sampling and held-out evaluation on its CPU nodes. The Part A benchmark was
repeated on a laptop. Results are in §7a and §8, pulled to
`artifacts/rudra/`; the report is `report/report.pdf` (source `report/report.tex`) and the talk `talk/talk.pptx`.
Before that, every stage ran end to end on a tiny stand-in model on CPU (`tests/smoke_all.sh`,
`tests/smoke_bonus.sh`, see *Smoke-test record*) and the job chains under a fake SLURM (`tests/test_chain.sh`).
The runs used unsloth's ungated copies of the checkpoints (Meta's repos needed an access request on day 1);
checked against Meta's release afterwards, their weights are byte-identical and Meta's files now replace them
(§7a, *Model provenance*).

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
                             sample_shards (N samplers in one CPU job), merge_rollouts, calibrate_round,
                             export_adapter, bench_sampler (+ --g-sweep), round_commands, async_sampler (+ async_sync.sh),
                             bhaskera_sft.py (SFT baseline through Bhaskera's own launcher and exporter),
                             stream_triad.c + bench_stream.sh (node bandwidth), manifest.py (sha256 of large files),
                             compare_checkpoints.py (the mirror vs official meta-llama files)
tests/                       C1..C5 (test_c*.py), test_kto.py, tiny model + weak verifier, smoke_all.sh, smoke_bonus.sh,
                             test_chain.sh + fake_slurm/ (time-limit chains under a fake SLURM)
eval/evaluate.py             held-out pass@1 / pass@8 (unbiased), table for the six models
analysis/report_figures.py   every required plot + results/analysis.json (numbers for the 5 questions)
slurm/                       submit.py (job chains; GPU: CPU smoke test first), job.sbatch, chain.py, site.env.example, job_env.sh
rudra/                       env.sh (shared Python env + every file in the team folder), bootstrap.sh (+ _compute.sh),
                             pack_results.sh (small results -> GitHub), cleanup.sh (caches / intermediate / all),
                             get_meta_llama.sh (official checkpoint, your token, run by hand once),
                             laptop/rudra.ps1 (runs queued scripts on Rudra over the laptop's ssh login)
rl/runctl.py                 time-limit control: stop in time, save, exit 99
gpu_budget.csv               one row per GPU job segment, written automatically (failed ones too)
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
| Round 2 | both runs start from the round-1 policy that sampled round 1; DPO reference = that policy (`--dpo-ref init`); B2 KL reference = base | iterative DPO anchored at the data-generating policy; B2's π_old is the new policy, stale round-0 data reweighted to it |
| Verifier | Lec27 reference (`lab/solutions/sql_env.py`) | passes all 21 `verifier_tests.txt`; set `RL_VERIFIER=path/to/my_env.py` to use your own Lec27 verifier |

## 3. Setup on Param Rudra (team folder `group_1`)

**Rules this follows.** Param Rudra is shared across India and crowded, so:
- Nothing is written outside `/scratch/ldls-iiitd/ldls2026/group_1`; `rudra/env.sh` points every cache and
  temporary file of every tool into `group_1/cache`.
- **Nothing is installed.** Python is the course's shared Bhaskera environment, used read-only:
  `ldls2026/master/env` (Python 3.12.16, torch 2.6.0+cu124, transformers 5.11.0, peft 0.22.0, accelerate 1.16.0,
  Bhaskera), the one the course's *Fine-tuning with Bhaskera* guide sets up with `master/env.sh`. `rudra/env.sh`
  does what that script does (PATH, CUDA_HOME) but keeps every cache in the team folder instead of
  `master/cache`. The only addition is bitsandbytes for the 3B QLoRA bonus (below). Rudra cannot reach PyPI;
  it does reach GitHub and Hugging Face.
- **Code arrives through GitHub** (`git clone` / `git pull` of this public repo), never by upload.
- Only what the runs need is kept: the llama.cpp source (~70 MB, no git history) stays only while the sampler
  may still change; `rudra/cleanup.sh intermediate` prunes it to the binaries and convert scripts (21 MB). When
  the project is done, `rudra/cleanup.sh all` deletes everything the runs made, once it is safe on GitHub.
- Trace collection runs on CPU nodes only; the GPU only scores stored tokens and trains. Fine-tuning uses
  Bhaskera (jobs refuse to fall back to plain transformers).
- The class shares one account, so no tokens or keys are stored there. The runs use the ungated `unsloth`
  copies of Llama-3.2-1B/3B-Instruct (the gated repos needed an access request on day 1). Once access was
  granted, `rudra/get_meta_llama.sh [1b|3b]` (run by hand; it reads the token without echo and never stores it)
  fetches the official files and `scripts/compare_checkpoints.py` checks weights, tokenizer, chat template and
  the token ids of every prompt against the copy the runs used (`results/checks/model_provenance.json`,
  `results/3b/checks/` for 3B). The 3B mirror's weights were deleted after its runs, so for 3B the script
  compares the official weights' sha256 with the mirror's Hugging Face listing at the revision the runs used,
  and fetches the mirror's weights only if those differ.
- At most 10 jobs (running + queued) for the *whole class*: one job chain can run several commands in a row
  (`:::`), so a whole round takes one queue slot.

```
group_1/
  rl-final/   this repo (git clone) + what the runs make: models/, data/, runs/, results/, slurm/logs, outbox/
  cache/      caches and temporary files only (each job's own temp folder is deleted when it ends)
```

### R1. Clone (login node)
```bash
ssh -p 4422 ldls-iiitd@paramrudra.iuac.res.in
cd /scratch/ldls-iiitd/ldls2026/group_1
git clone https://github.com/vedikajain2004/ldls-offpolicy-rl rl-final
cd rl-final && source rudra/env.sh          # in every new shell: the shared Python, caches in group_1
```
Later code changes: `git pull` (outputs, `slurm/site.env` and job records are not in git, so they stay).

### R2. `slurm/site.env`
`cp slurm/site.env.example slurm/site.env` (bootstrap does this if it is missing). What we found on Rudra:
the course reservation is `bhaskera` on GPU nodes rpgpu005–006 (`GPU_RESERVATION=bhaskera`), QoS
`ldls-iiitd_ext` with at most 10 jobs per user, CPU nodes have 48 cores (Xeon Gold 6240R) and 187 GB.
`TIME=00:40:00` is the limit we were told to use; if it changes (10 minutes again), change only this line.

### R3. Bootstrap (once; re-runnable)
```bash
bash rudra/bootstrap.sh                     # add --with-3b for the 3B bonus model
```
Login node: checks the shared environment imports torch, transformers, peft, accelerate and Bhaskera, and
fetches the pinned llama.cpp commit. Then one CPU job chain: downloads Llama-3.2-1B-Instruct, builds llama.cpp
and our sampler with gcc 12.4 into one self-contained executable (static libllama and C++ runtime, so jobs run it
without the compiler module), makes the Q4_K_M GGUF (BF16 intermediate deleted), builds the tiny model every
GPU job's smoke test uses, and runs `check_day1.py` (HF and GGUF agree on template, token ids and text).
Compute nodes have no git, cmake or PyPI: CMake's official wheel is copied into `group_1/cache` once
(`rudra/laptop/rudra.ps1` does this with a `.push`), unpacked only inside the build job. Re-running the chain
rebuilds the sampler whenever `sampler/` changed.

### R4. Interruptions: every job is a resumable chain
`slurm/submit.py` submits *chains*. A chain is one or more commands (`-- cmd1 ::: cmd2 ::: cmd3`) that may
need several jobs. Every long program works in small units, saves its state regularly, and continues from
it when started again; finished steps are skipped.

| what happens | what we do |
|---|---|
| the job reaches its time limit | SLURM warns it (3 min before a 40-min limit, 90 s before a 10-min one, `--signal=B:USR1@…`); it saves, exits 99, and the job submits the next segment of the chain |
| the limit is shorter than `site.env` says | `submit.py` asks for at most the partition's limit; jobs read their real end time from `squeue` |
| the node fails (SLURM requeues the job) | same job id restarts and resumes (`--requeue`, `SLURM_RESTART_COUNT`) |
| the job dies without warning and is not requeued (node failure, out of memory, killed) | `python slurm/submit.py --heal` finds the chain whose job vanished (`sacct`: NODE_FAIL, OUT_OF_MEMORY, …), records it and submits the next segment; every `submit.py` call does this first |
| how much is lost by a hard kill | sampling: the task in progress (finished tasks are kept, even from a killed job); prepass: ≤ 3 min; training: ≤ 4 min or 10 steps (`--ckpt-minutes`, `--ckpt-every`); async loop: the iteration / chunk in progress |
| a chain makes no progress | it stops after two segments without progress, or three lost jobs in a row (status `stopped`; `--resume` after fixing) |

| program | unit | resumed result |
|---|---|---|
| `scripts/sample.py`, `sample_shards.py`, `eval/evaluate.py` | one task (G completions) | identical to one run (each completion has its own random stream) |
| `rl/prepass.py` | 100 batches / 3 min | identical |
| `rl/train.py` | one optimizer step; checkpoint every 10 steps / 4 min | bit-identical adapter; the log drops steps that are redone |
| `rl/async_train.py` / `scripts/async_sampler.py` | one iteration / one chunk | continues at the next version / identical chunk |

Tested under a fake SLURM (`tests/test_chain.sh`, `tests/test_chain_failures.sh`): time limits of 30 s,
a node failure repaired by `--heal`, a requeued node failure, a limit cut from 40 min to 30 s and a two-step
chain; every output was identical to an uninterrupted run.
```bash
python slurm/submit.py --status            # every chain: status, segment, step, job
tail -f slurm/logs/rl-<purpose>.<jobid>.out
python slurm/submit.py --heal              # resubmit chains whose job vanished (also done by every call)
python slurm/submit.py --resume slurm/chains/<chain>.json   # a stopped / cancelled / needs-resume chain
scancel <jobid>                            # stop a chain; resubmitting the same command later continues it
```

### R5. Results to GitHub, and cleaning up
```bash
bash rudra/pack_results.sh                 # outbox/results-<time>.tar.gz: tables, checks, logs, run records
bash rudra/cleanup.sh caches --yes         # any time
bash rudra/cleanup.sh intermediate         # dry run: prepass files / eval completions no later step needs
bash rudra/cleanup.sh all                  # end of project (after the results are on GitHub)
```
The packed results go to GitHub through a laptop (Rudra has no GitHub credentials; the account is shared):
they are committed under `artifacts/`. Models, adapters and rollouts stay on Rudra until `cleanup.sh all`.

`rudra/laptop/rudra.ps1` is how this project was driven from a Windows laptop: started in a PowerShell window,
it runs the shell scripts dropped into its `rudra\queue\` folder *on Rudra* over the laptop's own ssh login
(`ssh -p 4422 … bash -s < file`), saves the output next to them, and copies files with `scp` (`.pull` /
`.push`). It runs nothing on the laptop itself, and retries connections that Rudra's busy login node drops.

### R6. If the shared environment changes
It belongs to the course, not to us. Every job logs the versions it imports and stops if Bhaskera, torch,
transformers, peft or accelerate cannot be imported. If it disappears, point `RL_PYENV` (in `rudra/env.sh`) at
another Python environment with torch ≥ 2.4 and transformers 5.x, and Bhaskera.

This happened once. Until 3 Dec the environment was `master/Bhaskera/.venv-bhaskera` (Python 3.11, torch
2.5.1, transformers 5.12.1, no peft or accelerate, which this repo then shipped in `third_party/pydeps`). On
4 Dec the course replaced it with `master/env` (Python 3.12, torch 2.6.0, transformers 5.11.0, peft 0.22.0,
accelerate 1.16.0). `rudra/env.sh` now points there; the vendored libraries are gone. Rounds 1–3, the KTO
runs, the asynchronous loop and the 3B bonus ran in the old environment; the ablations of 4 Dec ran in the new
one, and B2 rounds 1 and 2 were re-run there to measure what the change does by itself (`-env2` runs, §7a).

## 4. Run order (2 → 7 December)

`S` is short for `python slurm/submit.py`. GPU chains run their CPU smoke test first, so submit a GPU chain
once its input exists. One chain per round keeps the class's queue free.
```bash
cd /scratch/ldls-iiitd/ldls2026/group_1/rl-final && source rudra/env.sh && S="python slurm/submit.py"
```

**2–3 Dec: C1, round 0 sampling, baseline (CPU), and the sampler benchmark next to it**
```bash
$S --cpu c1 -- python scripts/sample.py --split train --limit 20 --grammar --out data/c1/rollouts.jsonl \
  ::: python tests/test_c1_behavior_logprobs.py --rollouts data/c1/rollouts.jsonl
$S --cpu r0main -- python scripts/sample_shards.py --parallel 4 --split train --round 0 --grammar --out data/r0/rollouts.jsonl \
  ::: python scripts/calibrate_round.py --rollouts data/r0/rollouts.jsonl --outdir data/r0 \
  ::: python eval/evaluate.py --name base --parallel 4
$S --cpu bench -- python scripts/bench_sampler.py --limit 10 --reps 3      # naive vs A1 vs A1+A2 (Part A)
```
C2–C4 do not depend on the model or the cluster; they pass in `docs/smoke_test.md`.

**Calibration (done on Rudra).** Zero-shot round 0: mean reward 0.113, 61% of train tasks with zero reward
variance, just over the brief's 60% retune line. The suggested retune, two worked examples in the shared
prefix (`RL_FEWSHOT=2`), raised the mean reward to 0.150 but made the zero-variance share worse (69%):

| tier | tasks | zero-shot pass / k=0 / k=8 / 0<k<8 | two-shot pass / k=0 / k=8 / 0<k<8 |
|---|---|---|---|
| 1 | 40 | 0.300 / 7 / 0 / 33 | 0.506 / 9 / 8 / 23 |
| 2 | 50 | 0.147 / 25 / 0 / 25 | 0.152 / 27 / 0 / 23 |
| 3 | 60 | 0.062 / 41 / 0 / 19 | 0.040 / 48 / 0 / 12 |
| 4 | 62 | 0.014 / 57 / 0 / 5 | 0.026 / 55 / 0 / 7 |

Easy tasks saturate and hard ones stay at 0/8, which no prompt block fixes. Zero-shot keeps more learning
signal (82 tasks with 0 < k < 8 and 96 DPO pairs, against 65 and 74), so training uses it (`FEWSHOT_K = 0`);
the two-shot round is kept as `data/r0-twoshot` / `base-twoshot`.

**3 Dec: round 1 on the GPU (one chain), then export, C5 and evaluation on CPU (one chain)**
```bash
$S r1 -- python -m rl.prepass --rollouts data/r0/rollouts.jsonl --out data/r0/prepass_base.pt \
  ::: python -m rl.train --loss dpo   --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --pairs data/r0/pairs_tok.jsonl --out runs/r1_dpo \
  ::: python -m rl.train --loss pg    --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_pg \
  ::: python -m rl.train --loss naive --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_naive \
  ::: python -m rl.train --loss kto   --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_kto
$S --cpu r1-eval --after <R1 JOB> -- python eval/evaluate.py --name dpo-r1 --lora runs/r1_dpo/adapter --parallel 4 \
  ::: python eval/evaluate.py --name pg-r1    --lora runs/r1_pg/adapter    --parallel 4 \
  ::: python eval/evaluate.py --name naive-r1 --lora runs/r1_naive/adapter --parallel 4 \
  ::: python eval/evaluate.py --name kto-r1   --lora runs/r1_kto/adapter   --parallel 4 \
  ::: python tests/test_c5_roundtrip.py --adapter runs/r1_pg/adapter --gguf-adapter runs/r1_pg/adapter.gguf
```
(each evaluation converts its adapter to GGUF first). Watch the first GPU minutes in `gpu_budget.csv`.

**4 Dec: round 2.** `python scripts/round_commands.py --round 2 --best runs/<r1_pg or r1_dpo>` prints the
round's three chains: CPU sampling + calibration with the better round-1 policy, GPU prepass 2 + DPO-r2 + B2-r2,
CPU evaluation.

**5 Dec: bonus, asynchronous loop and round 3**
```bash
$S --cpu async-sampler -- python scripts/async_sampler.py --worker 0 --of 1      # start first: v0 data
$S async-trainer -- python -m rl.async_train --root data/async --target-versions 12   # ~15 min later
# the trainer writes data/async/STOP at the target version, which ends the sampler chain too
python scripts/round_commands.py --round 3 --best runs/<better r2>
```

**6 Dec: bonus 3B (§8.3), own ablation**
```bash
$S r1-ablation -- python -m rl.train --loss pg --no-std-norm --rollouts data/r0/rollouts.jsonl \
       --prepass data/r0/prepass_base.pt --out runs/r1_pg_nostd          # Dr. GRPO ablation, reuses prepass 1
bash rudra/pack_results.sh                 # then the results go to GitHub (artifacts/); figures are drawn there
```

**7 Dec.** Report and talk from `artifacts/rudra/` (figures: `RL_OUTPUT_ROOT=artifacts/rudra python
analysis/report_figures.py`, and again with `RL_MODEL=3b`, on any machine with matplotlib); then
`bash rudra/cleanup.sh all --yes` on Rudra.

**Status (3 Dec):** everything above, every bonus and the extra ablations ran, and `cleanup.sh intermediate`
brought group_1 from 14 GB to 4.8 GB (the 1B model and GGUF, rollouts, adapters and logs remain).

**4 Dec: analysis gaps, in the new environment (R6)**
```bash
$S gaps -- python -m rl.prepass --rollouts data/r0/rollouts.jsonl --out data/r0/prepass_base.pt \
  ::: python -m rl.train --loss pg --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt --out runs/r1_pg_env2 \
  ::: python -m rl.train --loss pg --targets q_proj k_proj v_proj o_proj --rollouts data/r0/rollouts.jsonl \
        --prepass data/r0/prepass_base.pt --out runs/r1_pg_attn \
  ::: python -m rl.prepass --rollouts data/r1/rollouts.jsonl data/r0/rollouts.jsonl --old-adapter runs/r1_pg/adapter --out data/r1/prepass_r1.pt \
  ::: python -m rl.train --loss pg --init-adapter runs/r1_pg/adapter --rollouts data/r1/rollouts.jsonl --stale data/r0/rollouts.jsonl \
        --prepass data/r1/prepass_r1.pt --out runs/r2_pg_env2 \
  ::: python -m rl.train --loss pg --init-adapter runs/r1_pg/adapter --rollouts data/r1/rollouts.jsonl \
        --prepass data/r1/prepass_r1.pt --out runs/r2_pg_nostale
$S sft -- python scripts/bhaskera_sft.py --rollouts data/r0/rollouts.jsonl --out runs/sft_r1      # Q3 baseline
$S --cpu gaps-eval --after <GAPS JOB> -- python eval/evaluate.py --name pg-r1-env2 --lora runs/r1_pg_env2/adapter --parallel 4 \
  ::: python eval/evaluate.py --name pg-r1-attn --lora runs/r1_pg_attn/adapter --parallel 4 \
  ::: python eval/evaluate.py --name pg-r2-env2 --lora runs/r2_pg_env2/adapter --parallel 4 \
  ::: python eval/evaluate.py --name pg-r2-nostale --lora runs/r2_pg_nostale/adapter --parallel 4 ::: python eval/evaluate.py --table
$S --cpu sft-eval --after <SFT JOB> -- python eval/evaluate.py --name sft-r1 --lora runs/sft_r1/adapter --parallel 4
$S --cpu repro -- python eval/evaluate.py --name base-repro --parallel 4 \
  ::: python eval/evaluate.py --name pg-r1-repro --lora runs/r1_pg/adapter --parallel 4      # … dpo-r1, naive-r1, dpo-r2, pg-r2
$S --cpu --exclusive family2 -- bash scripts/bench_stream.sh \
  ::: python scripts/bench_sampler.py --limit 8 --reps 3 --g-sweep 1 2 4 8 16                # Q4, whole node
$S --cpu manifest -- python scripts/manifest.py                                               # sha256 of large files
bash rudra/pack_results.sh --with-rollouts
```

**5 Dec: naive ablation with three seeds; C5 on a Q8_0 base; Part A on the laptop**
```bash
T="python -m rl.train --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass_base.pt"
$S seeds -- python -m rl.prepass --rollouts data/r0/rollouts.jsonl --out data/r0/prepass_base.pt \
  ::: $T --loss pg --seed 1 --out runs/r1_pg_s1 ::: $T --loss pg --seed 2 --out runs/r1_pg_s2 \
  ::: $T --loss naive --seed 0 --out runs/r1_naive_env2 ::: $T --loss naive --seed 1 --out runs/r1_naive_s1 \
  ::: $T --loss naive --seed 2 --out runs/r1_naive_s2
$S --cpu seeds-eval --after <SEEDS JOB> -- python eval/evaluate.py --name pg-r1-s1 --lora runs/r1_pg_s1/adapter --parallel 4 \
  ::: …   # pg-r1-s2, naive-r1-env2, naive-r1-s1, naive-r1-s2 the same way
G=$PWD/models/gguf-q8
$S --cpu c5q8 -- env RL_GGUF_DIR=$G python scripts/build_gguf.py --quant Q8_0 --stage convert \
  ::: env RL_GGUF_DIR=$G python scripts/build_gguf.py --quant Q8_0 --stage quantize \
  ::: python tests/test_c5_roundtrip.py --adapter runs/r1_pg/adapter --gguf-adapter runs/r1_pg/adapter.gguf \
        --base-gguf $G/Llama-3.2-1B-Instruct-Q8_0.gguf --tag _q8
```
On the laptop (WSL): `bash rudra/laptop/laptop_bench.sh` builds llama.cpp and the sampler there and runs STREAM and
the same sampler benchmark on 8 threads, from the GGUF and tokenizer files the helper copied from Rudra; its results
are in `artifacts/laptop/`.

### GPU budget plan (measure the first job and adjust)
| Job | Estimate | Notes |
|---|---|---|
| prepass 1 | 5–10 min | forward only, 212 tasks × 8 |
| round 1: DPO / B2 / naive | 15 / 20 / 20 | B2 and naive use only the 0 < k < 8 groups |
| prepass 2 (fresh + stale) | 10 | old = round-1 adapter, ref = base |
| round 2: DPO / B2 | 15 / 20 | |
| own ablation | 20 | Dr. GRPO, or `--trainer-mask off` |
| **required part** | **≈ 2 h 10** | |
| bonus: KTO-r1 | 15–20 | reuses prepass 1 |
| bonus: round 3 (prepass 3, DPO, B2) | 45 | |
| bonus: async loop | 35–40 | one or two trainer segments |
| bonus: 3B QLoRA round 1 (prepass, B2, DPO, C5 HF side) | ≈ 70 | NF4 is slower than bf16; needs bitsandbytes (R6) |
| **with every bonus** | **≈ 5 h** | each chain segment re-loads the model (~1 min), counted in `gpu_budget.csv` |

**Used on Rudra** (`artifacts/rudra/gpu_budget.csv`, whole jobs including model loads): round 1 (prepass +
DPO + B2 + naive + KTO) 12 min · ablation + two KTO variants 7 · round 2 8 · round 3 8 · async run 1
30 + 12 · async run 2 33 · 3B round 1 5 (out of memory) + 12 · 3B C5 HF side 5 · 4 Dec ablations 12 · SFT
6 (export failed) + 6 · 5 Dec, three seeds of B2 and naive B2 10. **Total 166 GPU minutes in 14 jobs**, 41 of them in the two failed jobs and the
interrupted async run; well under the plan: B2 and DPO take 0.5–3 min per run on the 1B model. A copy of the
file is at the repository root (`gpu_budget.csv`).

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

## 7. Where each analysis question is answered
| Question | Inputs | Output |
|---|---|---|
| 1. quantisation as off-policyness | r0 rollouts + prepass 1; `runs/r1_pg` vs `runs/r1_naive` logs; held-out naive-r1 vs pg-r1 | `fig_logratio_hist.png`, `fig_train_pg.png`, `analysis.json:q1_quantisation` |
| 2. staleness | prepass 2 (round-0 data under the round-1 policy); `runs/r2_pg_env2` vs `runs/r2_pg_nostale` | `fig_ess_stale.png`, `analysis.json:q2_staleness` (sequence-level ESS vs per-token truncated weights), `analysis.json:ablations.q2_stale_data_round2` |
| 3. DPO vs PG data efficiency | `data/r*/round_stats.json`; `runs/sft_r1` (SFT via Bhaskera) | `analysis.json:q3_data_efficiency` (completions each loss learns from), held-out table, `ablations.sft_vs_*` |
| 4. dense family question | `results/bench_gsweep.csv` (exclusive node), `results/bench_stream.json`, `results/bench_sampler.csv`; `runs/r1_pg_attn` vs `runs/r1_pg_env2` | `fig_family_gsweep.png`, `fig_rollouts_per_hour.png`, `analysis.json:q4_family`, `q4_roofline_prediction`, `ablations.q4_lora_targets` |
| 5. own ablation | `runs/r1_pg_nostd` | its eval row + curves, `ablations.q5_std_norm` |
| bonus: rounds | `results/eval/{base,dpo-r*,pg-r*}.json` | `fig_pass_vs_round.png`, `analysis.json:bonus_pass_vs_round` |
| bonus: KTO vs DPO | `runs/r1_kto{,_signal,_pairs}`, `results/eval/kto*-r1.json` | `fig_train_kto.png`, held-out table, `analysis.json:bonus_kto` + `q3_data_efficiency`; §8.2 |
| bonus: 3B | `RL_MODEL=3b python analysis/report_figures.py` | everything above under `results/3b/`, compared with 1B in `results/compare_1b_3b.md` |
| bonus: async | `data/async/log.jsonl` | `fig_async_lag_ess.png`, `analysis.json:bonus_async` |

## 7a. Results (Param Rudra, Llama-3.2-1B; 3B in §8.3)
All numbers below come from `artifacts/rudra/` (pulled from Rudra; figures: `RL_OUTPUT_ROOT=artifacts/rudra
python analysis/report_figures.py`, which writes `artifacts/rudra/results/plots/` and `analysis.json`).

**Rounds** (train split, 212 tasks × G = 8, temperature 1, grammar on). Each round is sampled by the
previous round's B2 policy.

| round | sampled by | mean train reward | zero-variance groups | groups with signal | DPO pairs |
|---|---|---|---|---|---|
| 0 | base | 0.113 | 61% | 82 | 96 |
| 1 | pg-r1 | 0.207 | 50% | 106 | 138 |
| 2 | pg-r2 | 0.281 | 49% | 109 | 164 |

**Held-out** (40 tasks, 10 per tier, 16 samples each). Intervals are 95% bootstrap over tasks; "vs base" is
the paired difference on the same resampled tasks (`analysis.json:heldout`). Rounds 2 and 3 both start from
the previous B2 policy: pg-rN continues B2 on the new data (plus the previous round's data as stale), and
dpo-rN is DPO (2 passes) on the round's pairs from that same start, with the start as reference.

| model | pass@1 [95% CI] | vs base [95% CI] | pass@8 | format ok | length-capped |
|---|---|---|---|---|---|
| base | 0.122 [0.064, 0.189] | | 0.324 | 1.00 | 0.00 |
| dpo-r1 | 0.155 [0.100, 0.212] | +0.033 [−0.003, 0.069] | 0.464 | 0.97 | 0.03 |
| pg-r1 (B2) | 0.167 [0.095, 0.244] | +0.045 [0.023, 0.069] | 0.382 | 0.99 | 0.01 |
| naive-r1 (no IS) | 0.145 [0.075, 0.227] | +0.023 [0.003, 0.048] | 0.320 | 0.99 | 0.01 |
| pgnostd-r1 (ablation) | 0.169 [0.092, 0.248] | +0.047 [0.023, 0.072] | 0.369 | 0.99 | 0.01 |
| kto-r1 (all labels) | 0.252 [0.169, 0.341] | +0.130 [0.066, 0.200] | 0.492 | **0.69** | **0.31** |
| kto-pairs-r1 | 0.169 [0.105, 0.239] | +0.047 [0.016, 0.080] | 0.439 | 0.96 | 0.04 |
| kto-signal-r1 | 0.314 [0.203, 0.427] | +0.192 [0.106, 0.284] | 0.493 | 0.99 | 0.01 |
| dpo-r2 | 0.248 [0.166, 0.334] | +0.127 [0.062, 0.203] | 0.494 | 0.93 | 0.07 |
| pg-r2 | 0.211 [0.128, 0.295] | +0.089 [0.052, 0.133] | 0.429 | 0.99 | 0.01 |
| dpo-r3 | 0.367 [0.247, 0.492] | +0.245 [0.141, 0.356] | 0.500 | 0.97 | 0.03 |
| pg-r3 | 0.217 [0.139, 0.300] | +0.095 [0.052, 0.144] | 0.449 | 1.00 | 0.00 |
| async-v12 (fixed 16 steps) | 0.056 [0.028, 0.089] | −0.066 [−0.128, −0.006] | 0.245 | 0.77 | 0.23 |
| async2-v12 (`--steps auto`) | 0.359 [0.244, 0.470] | +0.237 [0.147, 0.334] | 0.500 | 1.00 | 0.00 |

Tiers 3–4 stay almost unsolved: only dpo-r1 gets anything there (one correct sample in 16 on each of the tier-4
tasks T23-01 and T23-08); every other 1B model has pass@8 = 0 on tiers 3–4. So 1B pass@1 is capped near 0.5 and
the gains across rounds are on tiers 1–2 (dpo-r3: tier 1 0.84, tier 2 0.63; base: 0.04, 0.44).

**Q1, quantisation as off-policyness** (round 0, 128,995 tokens, π_old = bf16 base, μ = Q4_K_M): per-token
log(π_old/μ) has mean −0.05, sd 0.34, mean |·| 0.14; 1.3% of tokens exceed log C (C = 2). 96.8% of tokens are
generated under the grammar; if the trainer ignored the mask, the sd would triple (0.99) and the mean would
shift to −0.13 (−0.14 on grammar steps, −0.008 on free text), which is finding 3 on the real model. Treating
μ as π_old (naive B2) clips 11% of tokens at step 0 (B2: 0%) and ends at 4× B2's KL (0.032 vs 0.007). On this
held-out split it scores 0.022 below B2 (0.145 vs 0.167; paired 95% interval [0.000, 0.044],
`analysis.json:ablations.naive_vs_b2_round1`), an interval that just touches zero. So both were trained again
with seeds 0, 1 and 2 in the new environment (`runs/r1_{pg,naive}_{env2,s1,s2}`, 5 Dec; 1.2–1.3 min each):

| seed | B2 pass@1 | naive pass@1 | B2 − naive [95% CI] |
|---|---|---|---|
| 0 | 0.173 | 0.133 | +0.041 [0.012, 0.077] |
| 1 | 0.169 | 0.142 | +0.027 [0.003, 0.055] |
| 2 | 0.161 | 0.119 | +0.042 [0.013, 0.080] |
| pooled (per-task mean over seeds) | 0.168 | 0.131 | **+0.036 [0.012, 0.068]** |

B2 is ahead in every seed (`analysis.json:ablations.naive_vs_b2_seeds`).

**Q2, staleness**: sequence-level importance weights are unusable here even for fresh data. ESS/N of the
round-0 data under the round-1 policy is 0.0007, and of round-1 data under the policy that sampled it 0.033,
because a sequence weight multiplies ~70 per-token Q4-vs-bf16 ratios (sd of log W: 5.2 stale, 4.0 fresh).
The per-token truncated weights B2 uses keep ESS/N at 0.94 (mean w 0.98, 1.3% truncated); round 2 gives the
same picture (sequence 0.053 stale / 0.087 fresh, per-token 0.94). Adding round 0's 656 completions as stale
data in round 2 (94 instead of 54 steps) changes held-out pass@1 by −0.002 [−0.022, 0.019] (0.197 with,
0.198 without): the truncated per-token weights make stale data harmless, but at this age it does not help.

**Q3, DPO vs PG data efficiency.** Of round 0's 1,696 completions DPO learns from 192 (96 pairs), B2 from 656
(the 82 groups with 0 < k < 8); 1,040 sit in zero-variance groups that neither uses. Per completion DPO is
ahead in round 1 (0.155 from 192 vs 0.167 from 656), and from round 2 on DPO on the B2 policy leads (0.248 and
0.367 vs 0.211 and 0.217). Baseline: SFT on the same 192 correct completions through Bhaskera's own launcher
(`scripts/bhaskera_sft.py`: LoRA r16 on all 7 projections, lr 1e-4, 8 rows per step, 50 steps, 3.7 min, then
Bhaskera's exporter) reaches **0.192 [0.11, 0.28]**: above B2 (paired +0.025 [0.002, 0.052]; +0.019 against B2
re-trained in the same environment) and DPO (+0.038 [−0.008, 0.089]).

**Q4, dense family: batching on the CPU sampler** (`fig_family_gsweep.png`, `analysis.json:q4_family`; 8 tasks,
3 repetitions, a whole node with `--exclusive`; STREAM triad 13 / 98 / 159 / 163 GB/s at 1 / 8 / 24 / 48
threads). Decode tokens/s of all G sequences together, mean of 3:

| G | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| A1 (one KV stream per sequence) | 34.5 | 40.6 | 58.5 | 64.4 | 65.1 |
| A1, unified KV | 36.7 | 35.1 | 42.9 | 71.3 | 116.6 |
| roofline, 163 GB/s, W + G·ctx·kv | 192 | 365 | 667 | 1,136 | 1,753 |

One sequence reaches 18% of what bandwidth allows, so a decode step on a 48-thread node costs more than its
0.81 GB of weight reads, and batching shares that fixed cost: 1.9× at G = 16 with per-sequence streams (flat
after G = 8), 3.2× with a unified cache, against 9.1× for the roofline. With one stream per sequence each holds
its own copy of the ~590-token prompt (39 MB in the f32 cache), 0.6 GB per step at G = 16; the unified cache
holds it once. The earlier sweep on a shared node is kept in `results/bench_shared_node/` (too noisy: G = 1 ran
at 24 and 39 tokens/s in two repetitions).
**LoRA targets:** all 7 projections train 11.3 M parameters at 39.7 GB peak and 1.28 min for 42 steps,
attention only (q, k, v, o) 3.4 M at 29.8 GB and 0.95 min. Held-out 0.173 vs 0.163, paired +0.011 [−0.006, 0.030].

**Q5, own ablation: no std-normalisation (Dr. GRPO).** 0.169 without, 0.167 with, paired −0.002 [−0.011, 0.008];
with binary rewards and G = 8 the group sd only ranges over 0.33–0.5.

**Late runs, the environment change and reproducibility** (`analysis.json:ablations`, `fig_ablations.png`). The
4 Dec runs ran in the new shared environment (R6), so each is compared with a reference re-trained there:

| model (4 Dec) | pass@1 [95% CI] | pass@8 | compared with | paired Δ [95% CI] |
|---|---|---|---|---|
| pg-r1-env2 (B2 r1 re-trained) | 0.173 [0.10, 0.26] | 0.353 | pg-r1 (3 Dec) | +0.006 [−0.008, 0.020] |
| pg-r2-env2 (B2 r2 re-trained) | 0.197 [0.12, 0.28] | 0.417 | pg-r2 (3 Dec) | −0.014 [−0.033, 0.002] |
| pg-r1-attn (LoRA q,k,v,o) | 0.163 [0.09, 0.24] | 0.353 | pg-r1-env2 | −0.011 [−0.030, 0.006] |
| pg-r2-nostale | 0.198 [0.12, 0.28] | 0.435 | pg-r2-env2 | +0.002 [−0.019, 0.022] |
| sft-r1 (Bhaskera) | 0.192 [0.11, 0.28] | 0.388 | pg-r1 / dpo-r1 | +0.025 [0.002, 0.052] / +0.038 [−0.008, 0.089] |

Re-evaluating six models (base, dpo-r1, pg-r1, naive-r1, dpo-r2, pg-r2) in the new environment gave identical
per-task results on all 40 tasks: evaluation is deterministic (fixed seeds, llama.cpp on CPU), so the
re-training differences above come from training, not evaluation.

**Model provenance.** The runs used the ungated copies `unsloth/Llama-3.2-1B-Instruct` at `5a8abab` and
`unsloth/Llama-3.2-3B-Instruct` at `006f5dc`, because Meta's gated repos needed an access request on day 1. Once
access came, `bash rudra/get_meta_llama.sh [1b|3b]` (your own token, typed at the prompt, not stored) fetched
Meta's files (1B at `9213176`, 3B at `0cb88a4`) and a CPU chain compared them (`results/checks/` and
`results/3b/checks/model_provenance.json`):

| | 1B | 3B |
|---|---|---|
| weight files (sha256) | identical | identical (against the sha256 recorded when the runs' GGUF was built; the copy was deleted after the bonus) |
| vocabulary, chat template | identical | identical |
| token ids of all 252 prompts; against the ids stored in round 0 | 252/252; 212/212 | 252/252; 212/212 |
| round-0 completions decoded by both tokenizers | 1,696/1,696 | 1,696/1,696 |
| config differences | the copy adds a padding token (128004), lists one end-of-sequence id instead of three, sets `max_length` | same |
| Q4_K_M GGUF rebuilt from Meta's files | all 147 tensors identical; one metadata key less (`tokenizer.ggml.padding_token_id`), 64 bytes smaller | 32 bytes smaller (the runs' GGUF was deleted, so only sizes and hashes can be compared) |
| held-out evaluation with that GGUF (same seeds) | the eight models of the results table (the six required and round 3): identical on all 40 tasks | base, dpo-r1: identical on all 40 tasks |

So the runs used Meta's model: same weights, same tokens, same sampler tensors; the padding token the copy adds
is the one our training code sets itself (`PAD = 128004`) and masks.

**Held-out completions, for rescoring.** The original evaluation outputs of 3 Dec were deleted by
`cleanup.sh intermediate` before `results/manifest.json` existed, so only their per-task counts were kept. The
re-evaluations above regenerate them with the same seeds, task for task identical to the reported results:
`artifacts/rudra/data/eval/<model>-meta.jsonl` (completions, rewards, token ids, log μ; grammar masks in
`.masks.json`) for base, dpo-r1, pg-r1, naive-r1, dpo-r2, pg-r2, dpo-r3 and pg-r3, with their sha256 in the manifest.
Each row's `rewards` are the Lec27 verifier's verdicts on its `completions`; `env/rl_sql_env.py`'s `reward(completion,
task)` (the Lec27 reference verifier, unchanged) recomputes them (checked: all 5,120 completions of the eight files
get the stored reward), and `eval/evaluate.py`'s `score_file` turns a file into pass@1 / pass@8. Meta's 1B files and the GGUF built from them then
replaced the copies on Rudra; the 3B checkpoint was deleted again, as `cleanup.sh intermediate` does once its results
exist. The check, for the record:
```bash
mkdir -p models/hf-official && ln -sfn ../hf/meta-llama-Llama-3.2-1B-Instruct models/hf-official/Llama-3.2-1B-Instruct
G=$PWD/models/gguf-official
$S --cpu provenance -- env RL_GGUF_DIR=$G python scripts/build_gguf.py --hf models/hf-official/Llama-3.2-1B-Instruct --stage convert \
  ::: env RL_GGUF_DIR=$G python scripts/build_gguf.py --hf models/hf-official/Llama-3.2-1B-Instruct --stage quantize \
  ::: python scripts/compare_checkpoints.py                                  # 3B: the same with RL_MODEL=3b
$S --cpu meta-eval -- python eval/evaluate.py --name base-meta --model $G/Llama-3.2-1B-Instruct-Q4_K_M.gguf --parallel 4 \
  ::: python eval/evaluate.py --name pg-r1-meta --lora runs/r1_pg/adapter --model $G/Llama-3.2-1B-Instruct-Q4_K_M.gguf --parallel 4
```
(the link gives Meta's folder the copy's folder name, which the converter writes into the GGUF; the shared
environment has no sentencepiece, which `build_gguf.py` replaces by a stand-in: Llama 3 converts from
`tokenizer.json`, and on the tiny model the result is byte-identical to a build with sentencepiece).

## 8. Bonus (all four)

Each bonus part reuses the main pipeline. Commands assume the required part is done.

### 8.1 A third round, and held-out pass@1 against round
Round N trains on data sampled by the better round-(N−1) policy (fresh) plus round-(N−2) data (stale,
reweighted to the new π_old), starting from that policy, with DPO's reference = that policy.
`scripts/round_commands.py` prints every command for a round, so round 3 is mechanical:
```bash
python scripts/round_commands.py --round 3 --best runs/r2_pg      # or runs/r2_dpo, whichever was better
```
Output: `fig_pass_vs_round.png` (DPO and B2 lineages, round 0 = base; naive and KTO as round-1 points).
Cost: ≈ 45 GPU minutes, one CPU sampling chain, two held-out evaluations.

### 8.2 KTO on unpaired verifier labels, compared with DPO on the same rollouts
`rl/losses.py:kto_loss` (Ethayarajh et al., 2024; Lec26) uses each completion's verifier label alone, so it
needs no pairs. The reference point z₀ is a detached, clamped KL estimate from mismatched (prompt, completion)
pairs of each step, as in the paper and TRL. Class weights follow the paper's rule λ_D·n_D ≈ λ_U·n_U.
The reference is the base model, exactly as for DPO-r1, and the rollouts are the same round-0 file.
```bash
python slurm/submit.py r1-kto -- python -m rl.train --loss kto --rollouts data/r0/rollouts.jsonl \
       --prepass data/r0/prepass_base.pt --out runs/r1_kto                     # reuses prepass 1
python scripts/export_adapter.py --adapter runs/r1_kto/adapter
python eval/evaluate.py --name kto-r1 --lora runs/r1_kto/adapter.gguf
```
`--kto-data all` (default) learns from every labelled completion, zero-variance groups included, which DPO
and B2 cannot use. `--kto-data signal` uses B2's data (every completion of the groups with 0 < k < G), and
`--kto-data pairs` exactly DPO's completions, for equal-data comparisons. `tests/test_kto.py` checks the loss
against TRL's KTOTrainer.

**Result on Rudra: the data choice decides the outcome** (`fig_train_kto.png`, held-out table in §7a):

| KTO data | completions (reward 1 / 0) | held-out pass@1 | format ok | length-capped |
|---|---|---|---|---|
| all labels | 1,696 (192 / 1,504) | 0.252 | 0.69 | 0.31 |
| groups with signal (B2's data) | 656 (192 / 464) | **0.314** | 0.99 | 0.01 |
| DPO's pair completions | 192 (96 / 96) | 0.169 | 0.96 | 0.04 |
| *DPO-r1, same completions as pairs* | *96 pairs* | *0.155* | *0.97* | *0.03* |

On exactly DPO's completions, KTO matches DPO (0.169 vs 0.155), so the loss itself is not the advantage. With
B2's data it is the best round-1 model, ahead of B2 itself (0.167) on the same 656 completions, with the same
2 passes and learning rate. Two differences remain, so this is not a pure loss comparison: KTO takes 82
optimiser steps of 16 completions where B2 takes 42 of 32, and its sequence-level sigmoid has no clip or KL
term, so it moves further from the reference than B2's clipped, KL-penalised token steps.
With all labels it degenerates: 1,040 of the 1,504 undesirable completions come from tasks where all 8 failed,
and KTO pushes them down until the sigmoid saturates (β·log π/π_ref ≈ −9.5 at the end, about 95 nats per
sequence), while z₀, the mismatched-pair KL estimate, stays near 0 (max 0.08) because those log-ratios are
negative and z₀ is clamped. On held-out, 31% of completions then run to the 384-token limit inside nested
subqueries with corrupted tokens (`ANDstu_id`, `WHEREdept_id`); its pass@1 stays high only because the
completions that do finish are right 37% of the time.

### 8.3 Llama-3.2-3B-Instruct with QLoRA, within the same GPU budget
`RL_MODEL=3b` switches every path (model, GGUF names, outputs under `data/3b`, `runs/3b`, `results/3b`). It
also switches the engine to a unified KV cache and no mmap, because Project 1 measured mmap adding 1.27 GB
peak RSS for 3B. Prepass and training default to QLoRA: Bhaskera's NF4 + double-quant base with fp32 LoRA.
π_ref is then the NF4 base, so μ (Q4_K_M) and π (NF4) are two different 4-bit quantisations of the same
weights. Q1's histogram for 3B shows how much bigger that gap is than 1B's bf16-vs-Q4_K_M gap.
```bash
export RL_MODEL=3b                                   # in this shell; the jobs inherit it
bash rudra/bootstrap.sh --with-3b                    # if not done at setup: 3B checkpoint + GGUF
# QLoRA needs bitsandbytes >= 0.46.1 (transformers 5's minimum), which the shared environment lacks, and Rudra
# cannot reach PyPI. The official 0.48.2 wheel, cut down on a laptop to its CUDA 12.4 and CPU libraries
# (5 MB instead of 59 MB; torch here is 2.5.1+cu124), is copied to group_1/cache and unpacked into
# group_1/cache/pyextra, which rudra/env.sh puts on PYTHONPATH (17 MB; removed by cleanup.sh)
python slurm/submit.py --cpu 3b-r0-sample -- python scripts/sample_shards.py --parallel 4 --split train --round 0 \
       --grammar --out data/3b/r0/rollouts.jsonl
python slurm/submit.py --cpu 3b-r0-calib --after <J> -- python scripts/calibrate_round.py --rollouts data/3b/r0/rollouts.jsonl --outdir data/3b/r0
python slurm/submit.py 3b-prepass1 -- python -m rl.prepass --qlora --rollouts data/3b/r0/rollouts.jsonl --out data/3b/r0/prepass_base.pt
python slurm/submit.py 3b-r1-pg  --after <P> -- python -m rl.train --qlora --loss pg  --rollouts data/3b/r0/rollouts.jsonl \
       --prepass data/3b/r0/prepass_base.pt --out runs/3b/r1_pg
python slurm/submit.py 3b-r1-dpo --after <P> -- python -m rl.train --qlora --loss dpo --rollouts data/3b/r0/rollouts.jsonl \
       --prepass data/3b/r0/prepass_base.pt --pairs data/3b/r0/pairs_tok.jsonl --out runs/3b/r1_dpo
# C5: llama.cpp side on a CPU node, HF side (fp32 3B) as a teacher-forced GPU job
python scripts/export_adapter.py --adapter runs/3b/r1_pg/adapter
python slurm/submit.py --cpu 3b-c5-llama -- python tests/test_c5_roundtrip.py --adapter runs/3b/r1_pg/adapter \
       --gguf-adapter runs/3b/r1_pg/adapter.gguf --stage llama
python slurm/submit.py 3b-c5 -- python tests/test_c5_roundtrip.py --adapter runs/3b/r1_pg/adapter --stage hf
python slurm/submit.py --cpu 3b-eval-base -- python eval/evaluate.py --name base --parallel 4      # and pg-r1, dpo-r1
python analysis/report_figures.py          # results/3b/...; then without RL_MODEL for results/compare_1b_3b.md
```
**Result on Rudra.** Round 0 with the 3B model: mean train reward 0.42 (1B: 0.11), 29% zero-variance groups
(1B: 61%), 151 groups with signal and 200 DPO pairs. QLoRA needs gradient checkpointing (now the default with
`--qlora`): the first attempt ran out of the 80 GB GPU on a 12k-token micro-batch. GPU time: prepass 1.5 min,
B2 76 steps 6.8 min, DPO 50 steps; 17 min for the chain including model loads, plus 5 min for C5's HF side.

| 3B, held-out | pass@1 [95% CI] | vs base | pass@8 | tier 3 / 4 pass@1 |
|---|---|---|---|---|
| base | 0.338 [0.247, 0.438] | | 0.709 | 0.138 / 0.031 |
| dpo-r1 | 0.470 [0.356, 0.586] | +0.133 [0.075, 0.191] | 0.770 | 0.125 / 0.119 |
| pg-r1 (B2) | 0.420 [0.319, 0.528] | +0.083 [0.050, 0.119] | 0.739 | 0.219 / 0.044 |

Unlike 1B, the 3B model solves some held-out tier-3 and tier-4 tasks. Quantisation as off-policyness is
about the same size as for 1B even though π_old is now an NF4 model, not bf16: sd of log(π_old/μ) 0.337 (1B
0.345), mean |·| 0.108 (0.144), 1.2% truncated at C (1.3%); without the trainer mask the sd would be 0.57.
C5 for 3B: 10/20 identical greedy outputs on the Q4_K_M base (control without adapter 7/20), and **20/20 on
a BF16 base**, effect correlation 0.997, engine gap 0.002 nats/token (`results/3b/checks/`). Side by side with
1B: `results/compare_1b_3b.md`.

`--qlora` is written out in the GPU commands on purpose: `submit.py`'s CPU smoke test runs with the tiny model,
and the flag makes it exercise the QLoRA path (bitsandbytes works on CPU). Budget: about 70 GPU minutes for
round 1. 3B samples about 2.5× slower than 1B (Project 1, laptop: 16 vs 39 tok/s), so its round 0 is a
longer CPU chain; start it early.

### 8.4 An asynchronous loop: a CPU node samples while the GPU trains
- **The CPU job chain** (`scripts/async_sampler.py`) samples the train split in small chunks until `STOP`.
  Before each chunk they read `data/async/policies/LATEST`, convert that adapter to GGUF if needed, and tag
  the chunk with its policy version.
- **The GPU job chain** (`rl/async_train.py`) repeats iterations until `--target-versions`. One iteration takes
  the newest chunks, computes π_old (current version) and π_ref teacher-forced (the GPU never samples), runs
  B2, and publishes version K+1. Chunks that arrive during the job are picked up by the next iteration.
- Both chains share `data/async/` on /scratch, so nothing has to be copied. (With laptops as samplers,
  `scripts/async_sync.sh` would push chunks and pull adapters.)

**Policy lag** = K − (the version that sampled the data), also logged in minutes. For every lag, the trainer
logs the sequence-level ESS/N and the per-token truncated weights.
```bash
# run 1 (data/async): fixed 16 B2 steps per version, 8-task chunks
python slurm/submit.py --cpu async-sampler -- python scripts/async_sampler.py --worker 0 --of 1
python slurm/submit.py async-trainer -- python -m rl.async_train --root data/async --target-versions 12
# run 2 (data/async2): 16-task chunks, steps per version from the new data
python slurm/submit.py --cpu async2-sampler -- python scripts/async_sampler.py --root data/async2 --chunk-tasks 16 --worker 0 --of 1
python slurm/submit.py async2-trainer -- python -m rl.async_train --root data/async2 --steps auto --target-versions 12
# the trainer writes data/async/STOP when it reaches --target-versions; the sampler chain then ends too
# (touch data/async/STOP by hand to stop both early)
# afterwards: evaluate the last version like any adapter, e.g. --name async-v<K> --lora data/async/policies/v<K>/adapter.gguf
```
Output: `fig_async_lag_ess.png` / `fig_async2_lag_ess.png` (how stale the data is; ESS/N against lag,
sequence-level vs per-token; what the sampler saw per policy version) and `analysis.json:bonus_async{,2}`.

**Run 1 on Rudra: a fixed number of steps per version overfits a slow sampler.** The sampler delivered one
8-task chunk (64 completions) per version, about every 2.5 min, most of it spent converting the new adapter
and loading the model. The trainer kept up to 6 chunks (≈ 15 groups with reward variance) and ran 16 B2
steps × 4 groups on them for every version, so each group was updated ~20 times during its stay in the window
(the synchronous rounds update each group twice): 192 steps in all, on 104 tasks. Mean lag 2.7 versions, up to 6. The
per-token weights registered the drift: mean w fell from 0.98 at lag 1 to 0.88 at lag 4 and 0.78 at lag 6
(at most 3.1% truncated), while sequence-level ESS/N was 0.04–0.11 at every lag. From version 5 on, the sampler's
completions got longer (62 tokens on average at version 2, 120–174 from version 5; up to 28% cut at the
384-token limit), and version 12 scores held-out pass@1 0.056, below the base model (0.122), with 23% of its
completions length-capped.

**Run 2: the same loop with the B2 budget tied to the new data works.** `--steps auto` sets each version's
steps to passes × (new groups with signal) / groups-per-step, the per-group budget of the synchronous rounds,
and the sampler takes 16-task chunks to amortise the adapter conversion. 12 versions took 47 steps (3–5 per
version, 5–10 new groups each) in one 33-minute GPU job. Mean lag 2.1 versions (up to 4); mean w stayed
0.98 at every lag and sequence-level ESS/N 0.11–0.14. The sampler's mean reward rose from 0.11 (version 0) to
0.30–0.45 (versions 8–10) with essentially no length-capped completions, and version 12 scores held-out
pass@1 **0.359** [0.244, 0.470] (+0.237 over base), pass@8 0.50, format ok 1.00, mean length 40 tokens: as good
as the best synchronous result (dpo-r3, 0.367) and better than B2's round 3 (0.217), after one pass over the
train split (192 of its 212 tasks sampled once) and 47 GPU steps.

## 9. Findings while building and running it (1–7: tiny-model smoke tests; 8–11: the real model on Rudra)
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
   C1 on Param Rudra: teacher-forced replay in the sampling layout reproduces every stored log-prob exactly
   (24 completions in three whole groups, 1,441 tokens, max |Δ| = 0; rerun with the GGUF built from Meta's files), but rescoring each completion in one forward pass differs by mean 0.022, max 0.45 (20
   completions, 1,239 tokens). The tiny model on the same machine agrees to 9e-4. Ruled out: thread count
   (1, 8, 48 give identical numbers), weight repacking (`--no-repack`), the llamafile GEMM path (built without
   it) and AVX-512 (AVX2-only build). The likely cause is the 8-bit requantisation of activations before each
   quantised matmul: summation-order differences of 1e-7 flip int8 roundings, and 16 layers amplify that.
   Consequences: (a) the stored μ is exact for what was sampled (replay proves it), so the importance weights
   are right; (b) μ is defined together with the batch layout (G sequences decoded together), like the engine
   flags of finding 1; (c) C1 passes on the replay layout and reports the single-pass gap.

10. **A1 is not only faster, it is also the more faithful engine path.** Scoring the benchmark completions
   with the fp32 HF model (`scripts/engine_accuracy.py`, 24 completions per path): median |log μ − log p_HF| is
   0.0048 for A1 (8 sequences decoded together), 0.0117 for the naive one-token-per-step path and 0.0177 for A1
   with FA + f16 KV (p95 0.61 / 0.63 / 0.66; the tails are Q4_K_M itself). Part A therefore compares speed per
   configuration and reports this distance alongside.

   **Part A** (10 train tasks × G = 8, max 384 new tokens, 3 repetitions, zero-shot prompt in every
   configuration), on one Rudra CPU node (48 threads, `--exclusive`) and on the laptop (i7-14700HX in WSL2,
   8 threads, STREAM triad 36.6 GB/s; `rudra/laptop/laptop_bench.sh`, results in `artifacts/laptop/`):

   | configuration | Rudra rollouts / h | laptop rollouts / h | prefill tokens / task | completion tokens (Rudra / laptop) |
   |---|---|---|---|---|
   | naive (G separate runs) | 1,206 ± 35 | 1,013 ± 8 | 4,726 | 87 / 94 |
   | A1 (shared prefix, one batch) | 2,293 ± 262 (1.9×) | 2,313 ± 44 (2.3×) | 78 | 90 / 112 |
   | A1 + A2 (grammar) | 3,443 ± 681 (2.9×) | 4,636 ± 30 (4.6×) | 78 | 57 / 59 |
   | A1 + A2, unified KV cache | 4,178 ± 1,144 (3.5×) | 5,720 ± 47 (5.6×) | 78 | 57 / 60 |

   Generated tokens per second rise 2.3× on the node and 3.6× on the laptop; A2 makes answers about a third
   shorter by ending them at the closing fence. On the node the second repetition of every A1 configuration ran
   20–50% slower than the other two (same node, identical outputs), hence its spread; the laptop's repetitions
   agree within 2%. The 8-thread laptop generates more tokens per second than the 48-thread node (95 vs 67 with
   A1 + A2 and a unified cache): one decode step on the node costs more than its weight reads (Q4, family
   question). Peak RSS on the laptop 2.03 GB, no swapping.
   A first run on 3 Dec (`results/bench_3dec_mixed_prompts/`, `data/bench_3dec_mixed_prompts/`) is discarded: its
   chain resumed in a shell where `RL_FEWSHOT=2` was left over from calibration, so every A1 configuration got the
   two-shot prompt and the naive one did not, which made A1's answers shorter and more often correct (mean reward
   0.61 vs 0.15) and inflated its speedup to 6×. Chains now keep their submit-time `RL_*` settings in every
   segment (`slurm/chain.py`), and `bench_sampler.py` refuses to write a table from configurations that sampled
   different prompts.

11. **C5 on Rudra: as specified (Q4_K_M base) it fails; the conversion itself is faithful, and the greedy
   disagreement is Q4_K_M's.** With the Q4_K_M base,
   llama.cpp + `adapter.gguf` and HF fp32 + merged adapter agree on 0 of 20 greedy outputs, diverging after
   about 5 tokens, mostly at a formatting choice (Q4 continues `SELECT name FROM`, fp32 prefers
   `SELECT name \nFROM`; HF's margin at the split: median 0.73 nats). The control without any adapter gives
   the same 0/20 (median margin 0.57), and the adapter's per-token effect on the 40 held-out gold answers
   (2,154 tokens) correlates 0.87 between the engines with equal size (mean |Δ log p| 0.068 vs 0.069). On an
   unquantised BF16 base (`--base-gguf bf16`), the same adapter.gguf gives 19/20 identical greedy outputs (the
   20th splits at a 0.03-nat tie; control 18/20), effect correlation 0.998 and an engine gap of 0.003
   nats/token, against 0.12 with Q4_K_M. On a Q8_0 base built from the same files (`build_gguf.py --quant Q8_0`,
   `--base-gguf <Q8_0 file> --tag _q8`), it gives 17/20 (control 15/20), effect correlation 0.978 and an engine
   gap of 0.016: agreement rises with the base's precision. So path A is the right conversion, and "greedy agreement" between a
   4-bit sampler and a bf16 trainer measures quantisation, not the adapter. The 3B QLoRA adapter gives the
   same picture: 10/20 on Q4_K_M (control 7/20), 20/20 on BF16 (§8.3).

## 10. Troubleshooting
| Symptom | Fix |
|---|---|
| `check_day1` token mismatch | the GGUF was built from another tokenizer/revision: rebuild with `build_gguf.py` from `models/hf` |
| C1 fails above 1e-3 in the replay layout | a bookkeeping bug, or the rollouts were sampled with other engine flags than the rescoring uses (`sampler.json` holds them) |
| `grammar masked every token` | the model produced a token sequence the grammar cannot continue (should not happen with this grammar); rerun with `-v` and report |
| `... completions have no prepass log-probs` | the prepass did not include that rollout file (round 2: pass both r1 and r0 files) |
| smoke test fails in `slurm/submit.py` | it runs the command with `RL_TINY=1 --dry-run` on `models/tiny-hf` (made by bootstrap); for a GPU job submitted before its input exists, wait for the input |
| chain `needs-resume` | the job could not run `sbatch` on the compute node: `python slurm/submit.py --resume <chain>` from the login node |
| chain `stopped` | `MAX_SEGMENTS` reached or a segment made no progress (job log says which); fix, then `--resume` |
| a job waits forever (`DependencyNeverSatisfied`) | its upstream chain failed; `scancel` it, fix the upstream, resubmit both |
| swap warning / RSS > 4.5 GB | close other programs; lower `-G` only for timing runs, never for training rollouts |
| `the shared environment cannot import what we need` in a job log | the course's `master/Bhaskera/.venv-bhaskera` changed: see R6 |
| QLoRA: "requires bitsandbytes >= 0.46.1" | bitsandbytes is missing from `group_1/cache/pyextra` or older than transformers 5 accepts (§8.3) |
| async trainer idles ("waiting for more") | no new chunks with reward variance yet: check the sampler chain is running, or lower `--min-new-tasks` |
| a file appeared under `$HOME` | `rudra/env.sh` was not sourced in that shell (every job sources it); move it into `group_1/cache` |

## Smoke-test record (this environment: 2 CPU cores, no GPU, tiny model)
See `docs/smoke_test.md` for the results of `tests/smoke_all.sh` and `tests/smoke_bonus.sh`.
