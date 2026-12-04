#!/usr/bin/env python3
"""Bonus check for KTO (rl/losses.py:kto_loss), in the spirit of C2/C3:

  (a) with pi_theta = pi_ref (z0 = 0) the loss is mean(lambda_y) / 2;
  (b) toy bandit: unpaired verifier labels on samples from a fixed, different mu -> KTO prefers the best action;
  (c) on 8 fixture examples (4 desirable, 4 undesirable) it equals TRL's KTOTrainer loss within 1e-4, with
      the SAME token ids, the same mismatched KL pairs and the same reference model (tiny model, CPU).

    python tests/test_kto.py        (needs models/tiny-hf for (c))
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RL_TINY", "1")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
import config  # noqa: E402
from rl.losses import kto_loss, kto_reference_point, seq_logprob  # noqa: E402

BETA = 0.1


def check_equal_policies() -> dict:
    g = torch.Generator().manual_seed(0)
    lp = torch.randn(10, generator=g)
    des = torch.tensor([True, False] * 5)
    z0 = kto_reference_point(lp, lp)
    loss, _ = kto_loss(lp, lp, des, z0, beta=BETA, lam_d=1.5, lam_u=1.0)
    want = torch.where(des, 1.5, 1.0).mean().item() / 2
    return {"loss": loss.item(), "expected": want, "abs_diff": abs(loss.item() - want)}


def check_bandit(steps: int = 400, n: int = 32) -> dict:
    mu = torch.tensor([0.40, 0.25, 0.20, 0.05, 0.10])
    best = 3
    g = torch.Generator().manual_seed(0)
    theta = torch.zeros(5, requires_grad=True)
    log_ref = torch.log(torch.full((5,), 0.2))
    opt = torch.optim.SGD([theta], lr=0.5)
    for _ in range(steps):
        a = torch.multinomial(mu, n, replacement=True, generator=g)
        des = a == best                                   # verifier label: unpaired, no contrast needed
        lp = torch.log_softmax(theta, -1)
        mis = a[torch.randperm(n, generator=g)]           # mismatched "completions" for z0
        z0 = kto_reference_point(lp[mis].detach(), log_ref[mis])
        n_d = int(des.sum())
        lam_d = min(10.0, (n - n_d) / max(1, n_d))
        loss, _ = kto_loss(lp[a], log_ref[a], des, z0, beta=BETA, lam_d=lam_d, lam_u=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p = torch.softmax(theta.detach(), -1)
    return {"final_probs": [round(x, 4) for x in p.tolist()], "argmax": int(p.argmax()), "p_best": p[best].item()}


def check_trl() -> dict:
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import KTOConfig, KTOTrainer
    from rl.envutil import load_tasks
    from rl.logprobs import completion_logprobs, make_batch
    from rl.prompts import render_messages

    tok = AutoTokenizer.from_pretrained(config.HF_DIR)
    pol = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype=torch.float32).eval()
    ref = copy.deepcopy(pol)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=gen))
    tasks = load_tasks("train")[::25][:8]
    rows = [{"prompt": render_messages(t),
             "completion": [{"role": "assistant", "content": f"```sql\n{t['gold_sql'] if i % 2 == 0 else 'SELECT 1'}\n```"}],
             "label": i % 2 == 0} for i, t in enumerate(tasks)]
    with tempfile.TemporaryDirectory() as d:
        args = KTOConfig(output_dir=d, beta=BETA, per_device_train_batch_size=8, report_to=[], use_cpu=True, bf16=False,
                         max_length=None, remove_unused_columns=False, desirable_weight=1.0, undesirable_weight=1.0)
        tr = KTOTrainer(model=pol, ref_model=ref, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok)
        batch = next(iter(tr.get_train_dataloader()))
        tr.model.eval()
        with torch.no_grad():
            trl_loss = float(tr.compute_loss(tr.model, batch))

    def split(ids, att, cm):
        ids, att, cm = ids.tolist(), att.tolist(), cm.tolist()
        real = [i for i, a in enumerate(att) if a]
        return {"prompt_ids": [ids[i] for i in real if not cm[i]], "token_ids": [ids[i] for i in real if cm[i]]}

    main = [split(*x) for x in zip(batch["input_ids"], batch["attention_mask"], batch["completion_mask"])]
    kl = [split(*x) for x in zip(batch["KL_input_ids"], batch["KL_attention_mask"], batch["KL_completion_mask"])]
    with torch.no_grad():
        def seq(model, items):
            b = make_batch(items, 0, "cpu")
            return seq_logprob(completion_logprobs(model, b), b["mask"])
        z0 = kto_reference_point(seq(pol, kl), seq(ref, kl))
        ours, m = kto_loss(seq(pol, main), seq(ref, main), torch.as_tensor(batch["label"], dtype=torch.bool), z0, beta=BETA)
    return {"trl_loss": trl_loss, "our_loss": ours.item(), "abs_diff": abs(trl_loss - ours.item()), "z0": float(z0)}


def test_kto_equal_policies():
    assert check_equal_policies()["abs_diff"] < 1e-7


def test_kto_bandit():
    assert check_bandit()["argmax"] == 3


def test_kto_matches_trl():
    assert check_trl()["abs_diff"] < 1e-4


if __name__ == "__main__":
    import platform
    import transformers
    try:
        import trl  # noqa: F401
        have_trl = True
    except ImportError:
        have_trl = False
    res = {"equal_policies": check_equal_policies(), "bandit": check_bandit(),
           "trl": check_trl() if have_trl else "not installed in this environment; compared where TRL is"}
    ok = (res["equal_policies"]["abs_diff"] < 1e-7 and res["bandit"]["argmax"] == 3
          and (not have_trl or res["trl"]["abs_diff"] < 1e-4))
    res.update({"trl_compared": have_trl, "pass": ok,
                "environment": {"host": platform.node(), "python": platform.python_version(),
                                "torch": torch.__version__, "transformers": transformers.__version__}})
    print(json.dumps(res, indent=1))
    (config.RESULTS_DIR / "checks").mkdir(parents=True, exist_ok=True)
    name = "kto_reference.json" if have_trl else "kto_reference_noTRL.json"
    (config.RESULTS_DIR / "checks" / name).write_text(json.dumps(res, indent=1))
    print("KTO check", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
