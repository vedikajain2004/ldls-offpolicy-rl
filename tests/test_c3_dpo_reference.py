#!/usr/bin/env python3
"""Check C3: our DPO loss (rl/losses.py) against the definition and against TRL.

  (a) with pi_theta = pi_ref the loss is exactly log 2;
  (b) on 8 fixture pairs it equals TRL DPOTrainer's loss (sigmoid / standard DPO, beta 0.1) within
      1e-4, with a tiny model on CPU.  Both losses are computed on the SAME token ids (TRL's own
      tokenisation), so the comparison tests the loss, not the chat template.

The fixture pairs are real text-to-SQL prompts: chosen = the gold query, rejected = a wrong one.
The policy is the tiny model; the reference is a perturbed copy, so the loss is not trivially log 2.

    python tests/test_c3_dpo_reference.py          (needs models/tiny-hf: tests/make_tiny_model.py)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RL_TINY", "1")
import config  # noqa: E402
from rl.logprobs import completion_logprobs, make_batch  # noqa: E402
from rl.losses import dpo_loss, seq_logprob  # noqa: E402
from rl.prompts import render_messages  # noqa: E402
from rl.envutil import load_tasks  # noqa: E402

BETA = 0.1
WRONG = ["SELECT name FROM students", "SELECT COUNT(*) FROM faculty", "SELECT * FROM courses WHERE credits = 4",
         "SELECT title FROM courses ORDER BY title", "SELECT AVG(cgpa) FROM students",
         "SELECT dept_id FROM departments", "SELECT name FROM faculty WHERE join_year > 2015",
         "SELECT code FROM courses LIMIT 3"]


def fixture_pairs():
    tasks = [t for t in load_tasks("train")][::25][:8]
    return [{"prompt": render_messages(t),
             "chosen": [{"role": "assistant", "content": f"```sql\n{t['gold_sql']}\n```"}],
             "rejected": [{"role": "assistant", "content": f"```sql\n{w}\n```"}]} for t, w in zip(tasks, WRONG)]


def load_models():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.HF_DIR)
    pol = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype=torch.float32)
    ref = copy.deepcopy(pol)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    return tok, pol.eval(), ref.eval()


def ours_from_trl_batch(pol, ref, batch, beta=BETA):
    """Rebuild prompt/completion ids from TRL's collated batch and apply our loss."""
    items = []
    for ids, att, cm in zip(batch["input_ids"], batch["attention_mask"], batch["completion_mask"]):
        ids, att, cm = ids.tolist(), att.tolist(), cm.tolist()
        real = [i for i, a in enumerate(att) if a]
        comp = [i for i in real if cm[i]]
        prompt = [ids[i] for i in real if not cm[i]]
        items.append({"prompt_ids": prompt, "token_ids": [ids[i] for i in comp]})
    b = make_batch(items, pad_id=0, device="cpu")
    with torch.no_grad():
        lp_pol = seq_logprob(completion_logprobs(pol, b), b["mask"])
        lp_ref = seq_logprob(completion_logprobs(ref, b), b["mask"])
    n = len(items) // 2                                  # TRL stacks [chosen..., rejected...]
    loss, m = dpo_loss(lp_pol[:n], lp_pol[n:], lp_ref[:n], lp_ref[n:], beta=beta)
    loss_same, _ = dpo_loss(lp_pol[:n], lp_pol[n:], lp_pol[:n], lp_pol[n:], beta=beta)
    return loss.item(), loss_same.item(), m


def trl_loss(tok, pol, ref, pairs):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    with tempfile.TemporaryDirectory() as d:
        args = DPOConfig(output_dir=d, beta=BETA, loss_type=["sigmoid"], per_device_train_batch_size=8,
                         report_to=[], use_cpu=True, bf16=False, fp16=False, max_length=None, logging_steps=1,
                         precompute_ref_log_probs=False, remove_unused_columns=False)
        tr = DPOTrainer(model=pol, ref_model=ref, args=args, train_dataset=Dataset.from_list(pairs),
                        processing_class=tok)
        batch = next(iter(tr.get_train_dataloader()))
        batch = {k: v.to("cpu") if hasattr(v, "to") else v for k, v in batch.items()}
        tr.model.eval()
        with torch.no_grad():
            loss = tr.compute_loss(tr.model, batch)
        return float(loss), batch


def run() -> dict:
    tok, pol, ref = load_models()
    pairs = fixture_pairs()
    trl, batch = trl_loss(tok, pol, ref, pairs)
    ours, same, m = ours_from_trl_batch(pol, ref, batch)
    return {"n_pairs": len(pairs), "trl_loss": trl, "our_loss": ours, "abs_diff": abs(trl - ours),
            "loss_when_pi_equals_ref": same, "log2": math.log(2), "our_margin": m["margin"],
            "our_accuracy": m["accuracy"]}


def test_c3():
    r = run()
    assert abs(r["loss_when_pi_equals_ref"] - math.log(2)) < 1e-6, r
    assert r["abs_diff"] < 1e-4, r


def run_without_trl() -> dict:
    """Part (a) only, for environments without TRL (Rudra's shared environment): loss = log 2 at pi = pi_ref."""
    tok, pol, ref = load_models()
    items = []
    for p in fixture_pairs():
        pids = tok.apply_chat_template(p["prompt"], add_generation_prompt=True, tokenize=True)
        pids = list(pids["input_ids"] if hasattr(pids, "keys") else pids)
        for c in (p["chosen"], p["rejected"]):
            items.append({"prompt_ids": pids, "token_ids": tok.encode(c[0]["content"], add_special_tokens=False)})
    items = items[0::2] + items[1::2]                    # [chosen..., rejected...]
    b = make_batch(items, pad_id=0, device="cpu")
    with torch.no_grad():
        lp = seq_logprob(completion_logprobs(pol, b), b["mask"])
    n = len(items) // 2
    same, _ = dpo_loss(lp[:n], lp[n:], lp[:n], lp[n:], beta=BETA)
    return {"n_pairs": n, "loss_when_pi_equals_ref": same.item(), "log2": math.log(2),
            "trl": "not installed in this environment; the TRL comparison runs where TRL is (README section 6)"}


def environment() -> dict:
    import platform
    import transformers
    return {"host": platform.node(), "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__}


if __name__ == "__main__":
    try:
        import trl  # noqa: F401
        have_trl = True
    except ImportError:
        have_trl = False
    r = run() if have_trl else run_without_trl()
    ok = abs(r["loss_when_pi_equals_ref"] - math.log(2)) < 1e-6 and (not have_trl or r["abs_diff"] < 1e-4)
    r.update({"trl_compared": have_trl, "environment": environment(), "pass": ok})
    print(json.dumps(r, indent=1))
    (config.RESULTS_DIR / "checks").mkdir(parents=True, exist_ok=True)
    name = "c3_dpo_reference.json" if have_trl else "c3_dpo_reference_noTRL.json"
    (config.RESULTS_DIR / "checks" / name).write_text(json.dumps(r, indent=1))
    print("C3", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
