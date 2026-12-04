#!/usr/bin/env python3
"""Check C4: on-policy limit.  With mu = pi_old = pi_theta and no clipping active, the autograd
gradient of the B2 loss equals the gradient of REINFORCE with a group baseline (same token
normalisation).  Also checks that splitting the step into micro-batches with the step-level
normaliser gives the full-batch gradient (what rl/train.py does).

Uses a tiny random Llama (vocab 97, 2 layers) on CPU in float64, so the comparison is exact.

    python tests/test_c4_onpolicy_limit.py     (or: pytest tests/test_c4_onpolicy_limit.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from rl.logprobs import completion_logprobs, make_batch  # noqa: E402
from rl.losses import group_advantages, pg_loss, reinforce_loss  # noqa: E402


def tiny_model(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(cfg).double()


def fake_groups(n_groups=3, G=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    items, rewards = [], []
    for k in range(n_groups):
        prompt = torch.randint(3, 97, (int(torch.randint(5, 12, (1,), generator=g)),), generator=g).tolist()
        for i in range(G):
            y = torch.randint(3, 97, (int(torch.randint(2, 9, (1,), generator=g)),), generator=g).tolist()
            items.append({"prompt_ids": prompt, "token_ids": y})
        rewards.append(torch.randint(0, 2, (G,), generator=g).double())
        rewards[-1][0], rewards[-1][1] = 1.0, 0.0          # make sure every group has variance
    return items, torch.stack(rewards)


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return [p.grad.detach().clone() for p in model.parameters()]


def run(beta=0.02) -> dict:
    model = tiny_model()
    items, rewards = fake_groups()
    adv = group_advantages(rewards).reshape(-1)
    batch = make_batch(items, pad_id=0, device="cpu")
    # B2 with mu = pi_old = pi_theta (all equal to the current policy, values taken before the step)
    lp = completion_logprobs(model, batch).double()
    frozen = lp.detach()
    loss_b2, m = pg_loss(lp, frozen, frozen, frozen, adv, batch["mask"], eps=0.2, C=2.0, beta=beta)
    g_b2 = grads(model, loss_b2)
    lp = completion_logprobs(model, batch).double()
    g_rf = grads(model, reinforce_loss(lp, adv, batch["mask"]))
    max_abs = max((a - b).abs().max().item() for a, b in zip(g_b2, g_rf))
    scale = max(b.abs().max().item() for b in g_rf)

    # micro-batches with the step-level normaliser == full batch
    n_tok = batch["mask"].sum().item()
    acc = [torch.zeros_like(p) for p in model.parameters()]
    for idx in (list(range(0, 5)), list(range(5, len(items)))):
        sub = make_batch([items[i] for i in idx], pad_id=0, device="cpu")
        lp = completion_logprobs(model, sub).double()
        fz = lp.detach()
        loss, _ = pg_loss(lp, fz, fz, fz, adv[idx], sub["mask"], beta=beta, n_tokens=n_tok)
        for a, g in zip(acc, grads(model, loss)):
            a += g
    max_abs_mb = max((a - b).abs().max().item() for a, b in zip(acc, g_b2))
    return {"clip_frac": m["clip_frac"], "mean_w": m["mean_w"], "max_abs_grad_diff": max_abs, "grad_scale": scale,
            "max_abs_grad_diff_microbatch": max_abs_mb, "beta": beta}


def test_c4_matches_reinforce():
    r = run()
    assert r["clip_frac"] == 0.0 and abs(r["mean_w"] - 1) < 1e-12
    assert r["max_abs_grad_diff"] <= 1e-10 * max(1.0, r["grad_scale"]), r
    assert r["max_abs_grad_diff_microbatch"] <= 1e-10 * max(1.0, r["grad_scale"]), r


if __name__ == "__main__":
    res = {"beta_0.02": run(0.02), "beta_0": run(0.0)}
    ok = all(r["clip_frac"] == 0.0 and r["max_abs_grad_diff"] <= 1e-10 * max(1, r["grad_scale"])
             and r["max_abs_grad_diff_microbatch"] <= 1e-10 * max(1, r["grad_scale"]) for r in res.values())
    res["pass"] = ok
    import platform
    import transformers
    res["environment"] = {"host": platform.node(), "python": platform.python_version(), "torch": torch.__version__,
                          "transformers": transformers.__version__}
    print(json.dumps(res, indent=1))
    (config.RESULTS_DIR / "checks").mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "checks" / "c4_onpolicy_limit.json").write_text(json.dumps(res, indent=1))
    print("C4", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
