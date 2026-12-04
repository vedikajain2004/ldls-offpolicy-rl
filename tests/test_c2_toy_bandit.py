#!/usr/bin/env python3
"""Check C2: toy bandit.  A softmax policy over 5 actions learns from samples of a FIXED, different
behaviour policy mu.

  * B2 (rho around pi_old, truncated w = min(pi_old/mu, C)) converges to the best action.
  * DPO on pairs mined from the same bandit prefers the best action.
The reward is verifier-like: 1 for the correct action, 0 otherwise (as in text-to-SQL).

Extras (printed, not asserted):
  * naive B2 (pi_old := mu, w = 1): with a fixed mu the clip keeps pi_theta within [1-eps, 1+eps] * mu
    for the actions it learns from, so it cannot move far from mu.  In the real project mu is re-drawn
    every round, so the effect is milder, but this is the mechanism.
  * graded rewards: when several actions beat the mu-average reward and pi_old/mu exceeds C, truncation
    biases the fixed point towards pi(a) ~ min(pi(a), C mu(a)) * A(a) (the V-trace fixed point), i.e. a
    mixture.  C = 1e9 (no truncation) recovers the best action.  In the project mu ~ pi_old up to
    quantisation, so pi_old/mu stays near 1 and truncation rarely bites (see analysis/q1).

    python tests/test_c2_toy_bandit.py        (or: pytest tests/test_c2_toy_bandit.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from rl.losses import dpo_loss, group_advantages, pg_loss  # noqa: E402

REWARD = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])      # verifier-like: only action 3 is correct
GRADED = torch.tensor([0.0, 0.3, 0.1, 1.0, 0.5])      # extra: several partly good actions
MU = torch.tensor([0.40, 0.25, 0.20, 0.05, 0.10])     # mu rarely plays the best action
BEST = 3


def run_pg(naive: bool, rounds: int = 60, groups: int = 16, G: int = 8, passes: int = 2, lr: float = 0.5,
           eps: float = 0.2, C: float = 2.0, beta: float = 0.0, seed: int = 0, reward=None) -> dict:
    reward = REWARD if reward is None else reward
    g = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)
    opt = torch.optim.SGD([theta], lr=lr)
    log_ref = torch.log(torch.full((5,), 0.2))
    hist = []
    for _ in range(rounds):
        log_old = torch.log_softmax(theta.detach(), -1)           # pi_old: policy at the start of the round
        a = torch.multinomial(MU, groups * G, replacement=True, generator=g).view(groups, G)
        r = reward[a]
        adv = group_advantages(r).view(-1)
        a = a.view(-1)
        for _ in range(passes):
            for mb in torch.randperm(groups * G, generator=g).view(4, -1):
                logp_new = torch.log_softmax(theta, -1)[a[mb]].unsqueeze(-1)       # [B, 1] one "token"
                loss, m = pg_loss(logp_new, log_old[a[mb]].unsqueeze(-1), torch.log(MU)[a[mb]].unsqueeze(-1),
                                  log_ref[a[mb]].unsqueeze(-1), adv[mb], torch.ones(len(mb), 1),
                                  eps=eps, C=C, beta=beta, naive=naive)
                opt.zero_grad()
                loss.backward()
                opt.step()
        hist.append(torch.softmax(theta.detach(), -1)[BEST].item())
    p = torch.softmax(theta.detach(), -1)
    return {"final_probs": [round(x, 4) for x in p.tolist()], "p_best": p[BEST].item(), "p_best_curve": hist[::10]}


def run_dpo(steps: int = 400, pairs: int = 32, lr: float = 0.5, beta: float = 0.1, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)
    log_ref = torch.log(torch.full((5,), 0.2))
    opt = torch.optim.SGD([theta], lr=lr)
    accs = []
    for _ in range(steps):
        a = torch.multinomial(MU, 2 * pairs, replacement=True, generator=g).view(pairs, 2)
        ra, rb = REWARD[a[:, 0]], REWARD[a[:, 1]]
        keep = ra != rb                                          # only pairs with contrast (as mine_pairs)
        win = torch.where(ra > rb, a[:, 0], a[:, 1])[keep]
        lose = torch.where(ra > rb, a[:, 1], a[:, 0])[keep]
        lp = torch.log_softmax(theta, -1)
        loss, m = dpo_loss(lp[win], lp[lose], log_ref[win], log_ref[lose], beta=beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        accs.append(m["accuracy"])
    p = torch.softmax(theta.detach(), -1)
    return {"final_probs": [round(x, 4) for x in p.tolist()], "argmax": int(p.argmax()), "p_best": p[BEST].item(),
            "final_pref_accuracy": sum(accs[-20:]) / 20}


def test_c2_pg_converges():
    res = run_pg(naive=False)
    assert res["p_best"] > 0.9, res


def test_c2_dpo_prefers_best():
    res = run_dpo()
    assert res["argmax"] == BEST, res


if __name__ == "__main__":
    out = {"mu": [round(x, 3) for x in MU.tolist()], "reward": REWARD.tolist(),
           "B2": run_pg(naive=False), "naive_B2": run_pg(naive=True), "DPO": run_dpo(),
           "extra_graded_reward": {"reward": [round(x, 2) for x in GRADED.tolist()],
                                   "B2_C2": run_pg(naive=False, reward=GRADED),
                                   "B2_no_truncation": run_pg(naive=False, reward=GRADED, C=1e9, rounds=120)}}
    ok = out["B2"]["p_best"] > 0.9 and out["DPO"]["argmax"] == BEST
    out["pass"] = ok
    import platform
    import transformers
    out["environment"] = {"host": platform.node(), "python": platform.python_version(), "torch": torch.__version__,
                          "transformers": transformers.__version__}
    print(json.dumps(out, indent=1))
    (config.RESULTS_DIR / "checks").mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "checks" / "c2_toy_bandit.json").write_text(json.dumps(out, indent=1))
    print("C2", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
