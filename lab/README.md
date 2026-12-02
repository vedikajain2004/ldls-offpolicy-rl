# Lecture 27 lab: build an RL environment for text-to-SQL

You will build the reward side of an RL-with-verifiable-rewards (RLVR) environment: given a
question about a university database and a model's answer, decide whether the answer is right.
Then you will calibrate the task set against a real model, break each other's verifiers, and turn
the same rollouts into DPO pairs.

**You need:** Python 3.9 or newer. Nothing to install: the lab uses only the standard library and `sqlite3`.
On WSL, copy the `lab/` folder into your Linux home first (`cp -r lab ~/lab`). Running from `/mnt/c`
or `/mnt/d` makes every database open about 30x slower.

Check that it works:

```bash
cd lab
python tools/show_task.py T07-01
```

## What is here

```
data/   campus_v0.db, campus_v1.db, campus_v2.db   three databases, same schema, different contents
        schema.sql                                 the schema the model sees in its prompt
        tasks.jsonl                                252 questions with gold SQL (212 train, 40 held-out)
        rollouts.jsonl                             8 sampled answers per question from the base model
        build_db.py, make_tasks.py                 how the databases and tasks were generated
env/    sqlkit.py           shared plumbing: prompt, read-only SQL runner (do not edit)
        env_template.py     your starting point  -> copy to env/my_env.py
        env_weak.py         a hackable verifier for the red-team warm-up
        verifier_tests.txt  unit tests for verifiers
tools/  test_verifier.py    run the unit tests against an environment
        calibrate.py        pass rate per task under your verifier; GRPO zero-gradient fraction
        score_attacks.py    run attacks against a verifier
        mine_pairs.py       DPO pairs from the rollouts
        show_task.py        inspect one task, its gold results and its rollouts
worksheet.md                the red-team worksheet for LAB 3
attacks_example.txt         the attack file format
```

`data/rollouts.jsonl` was sampled before class on the cluster with `train/sample_rollouts.py`:
the base model answered every question 8 times at temperature 1.0, with the prompt from `sqlkit.render_prompt`.

## In class

| When | What | Command |
|---|---|---|
| LAB 1 (8 min) | Copy the template and fill in `parse`, `results_match`, `reward` | `cp env/env_template.py env/my_env.py`<br>`python tools/test_verifier.py --env env/my_env.py` |
| LAB 2 (6 min) | Calibrate: how many tasks give GRPO zero gradient? | `python tools/calibrate.py --env env/my_env.py` |
| LAB 3 (10 min) | Warm-up: attack the weak verifier | `cp attacks_example.txt attacks.txt`<br>`python tools/score_attacks.py --env env/env_weak.py --attacks attacks.txt` |
| | Swap: attack your neighbour's `my_env.py` | `python tools/score_attacks.py --env their_env.py --attacks attacks.txt` |
| | Patch: every attack that landed becomes a test; fix and rerun | `python tools/test_verifier.py --env env/my_env.py` |
| LAB 4 (optional) | Mine DPO pairs from the same rollouts | `python tools/mine_pairs.py --env env/my_env.py` |

Useful at any time: `python tools/show_task.py T06-02 --rollouts --env env/my_env.py`
shows a task, its gold results on all three databases and the 8 sampled answers with your verifier's scores.

## Regenerating the data

Everything in `data/` except `rollouts.jsonl` is deterministic:

```bash
python data/build_db.py     # the three databases + schema.sql
python data/make_tasks.py   # tasks.jsonl
```
