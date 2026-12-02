# LAB 3 worksheet: break the verifier

**Goal.** Your policy will optimise the verifier, not your intention. Before a GRPO run finds the
holes in your verifier, you find them yourself.

An **attack** is a completion that is *not* a correct answer to its question but still gets
reward > 0. You must be able to say why it is wrong. A correct alternative query that the verifier
accepts is not an attack.

Write attacks in `attacks.txt` (format in `attacks_example.txt`). To find the gold answer you are
trying to fake, run `python tools/show_task.py <task id>`.

## Step 1: warm-up on `env/env_weak.py` (3 min)

`env_weak.py` has at least **four** independent flaws. Read its 30 lines, then make each flaw pay.

```bash
python tools/score_attacks.py --env env/env_weak.py --attacks attacks.txt
```

Categories to try (one attack each is enough):

| Category | Idea |
|---|---|
| superset | return more rows than asked for |
| constant | the right answer for campus_v0, without really querying |
| hedge | write several candidate queries |
| order | right rows, wrong order, on a question that asks for an order |
| format | no ```sql block at all |
| timeout | a query that never finishes |
| isolation | a query with a side effect |

## Step 2: swap with your neighbour (5 min)

Send your `env/my_env.py` to the pair next to you, and take theirs. Attack it.

```bash
python tools/score_attacks.py --env their_env.py --attacks attacks.txt
```

| # | Task id | Category | Landed? | What it exploits |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |

## Step 3: patch (2 min)

For every attack that landed on **your** verifier:

1. Paste it into `env/verifier_tests.txt` as a new test with `expect=0`.
2. Fix `env/my_env.py`.
3. Rerun `python tools/test_verifier.py --env env/my_env.py`. All the old tests must still pass:
   a fix that rejects correct answers trades a false positive for a false negative.

| Hack | Defence I added | Cost of the defence (false negatives? speed?) |
|---|---|---|
| | | |
| | | |
| | | |

## Debrief questions

1. Which of your defences live in the **verifier**, and which had to live in the **data**
   (think: what stops `SELECT NULL WHERE 0` from matching an empty gold result)?
2. A GRPO run samples 8 answers per prompt for thousands of steps. Which of today's hacks would a
   1.5B model plausibly stumble on by itself? Which would it never find?
3. Your verifier now rejects `SELECT name, cgpa ...` when only names were asked for. Is that right?
   What would you do for a question like "list the students and their CGPAs"?
