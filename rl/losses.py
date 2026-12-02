"""Part B: the two losses, written from scratch in PyTorch (TRL is used only as a reference in check C3).

All inputs are per-token log-probabilities of the COMPLETION tokens, shape [B, T], right-padded, with
`mask` [B, T] = 1 on real tokens.  They are computed teacher-forced (rl/logprobs.py) except
`logp_mu`, which the CPU sampler stored in the rollout file (behaviour policy mu = Q4_K_M llama.cpp).

    B1  DPO      L = -log sigma( beta * [ (log pi(y+) - log ref(y+)) - (log pi(y-) - log ref(y-)) ] )
    B2  off-policy clipped PG with two ratios
            rho_t = pi_theta(y_t) / pi_old(y_t)                 trust region (PPO), around pi_old
            w_t   = sg[ min( pi_old(y_t) / mu(y_t), C ) ]       truncated importance weight, mu -> pi_old
            L = -1/sum_i|y_i| * sum_{i,t} w_t * min(rho_t A_i, clip(rho_t, 1-eps, 1+eps) A_i)  + beta * KL_k3(pi_theta || pi_ref)
    naive B2  w_t = 1 and pi_old := mu (ignores the sampler/trainer mismatch; the required ablation)
    KTO (bonus) on unpaired verifier labels, see kto_loss
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def seq_logprob(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log pi(y | x) = sum of the token log-probs of the completion."""
    return (logp * mask).sum(-1)


# ------------------------------------------------------------------------------------------- B1: DPO
def dpo_loss(pol_chosen: torch.Tensor, pol_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float = 0.1):
    """Inputs are SEQUENCE log-probs [P] (sum over tokens).  Returns (loss, metrics)."""
    chosen_reward = beta * (pol_chosen - ref_chosen)          # implicit rewards  beta * log pi/ref
    rejected_reward = beta * (pol_rejected - ref_rejected)
    logits = chosen_reward - rejected_reward
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {
            "loss": loss.item(),
            "margin": logits.mean().item(),                    # implicit reward margin
            "accuracy": (logits > 0).float().mean().item(),    # preference accuracy
            "chosen_reward": chosen_reward.mean().item(),
            "rejected_reward": rejected_reward.mean().item(),
        }
    return loss, metrics


# ------------------------------------------------------------------------------------------- B2: PG
def group_advantages(rewards: torch.Tensor, std_norm: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """rewards [n_groups, G] -> A_i = (r_i - mean) / (std + eps)   (std_norm=False: Dr. GRPO, no division)."""
    centred = rewards - rewards.mean(-1, keepdim=True)
    if not std_norm:
        return centred
    return centred / (rewards.std(-1, unbiased=False, keepdim=True) + eps)


def kl_k3(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimator of KL(pi_theta || pi_ref): exp(d) - d - 1 with d = log ref - log pi (>= 0)."""
    d = logp_ref - logp_new
    return torch.exp(d) - d - 1.0


def pg_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_mu: torch.Tensor, logp_ref: torch.Tensor,
            adv: torch.Tensor, mask: torch.Tensor, eps: float = 0.2, C: float = 2.0, beta: float = 0.02,
            naive: bool = False, n_tokens: float | None = None):
    """Off-policy clipped policy gradient (B2).

    adv [B] is the group-normalised advantage of each completion.  `n_tokens` is the normaliser
    sum_i |y_i| over the whole optimiser step (pass it when the step is split into micro-batches,
    so that the accumulated gradient equals the full-batch one); default: tokens in this batch.
    """
    mask = mask.to(logp_new.dtype)
    if naive:                                                   # ignore mu != pi_old
        logp_old = logp_mu
        w = torch.ones_like(logp_new)
    else:
        w = torch.exp(logp_old - logp_mu).clamp(max=C).detach()
    logp_old = logp_old.detach()
    ratio = torch.exp(logp_new - logp_old)                      # rho_t
    A = adv.to(logp_new.dtype).unsqueeze(-1)
    surr = torch.minimum(ratio * A, ratio.clamp(1.0 - eps, 1.0 + eps) * A)
    n = mask.sum() if n_tokens is None else torch.as_tensor(n_tokens, dtype=logp_new.dtype)
    pg = -(w * surr * mask).sum() / n
    kl = (kl_k3(logp_new, logp_ref.detach()) * mask).sum() / n
    loss = pg + beta * kl

    with torch.no_grad():
        m = mask.bool()
        tot = m.sum().clamp(min=1)
        clipped = ((A > 0) & (ratio > 1 + eps)) | ((A < 0) & (ratio < 1 - eps))   # gradient is zero there
        is_w = torch.exp(logp_old - logp_mu)
        metrics = {
            "pg_loss": (pg * n / tot).item(),                     # per-token, independent of micro-batching
            "kl": (kl * n / tot).item(),
            "clip_frac": (clipped & m).sum().item() / tot.item(),
            "outside_trust_frac": (((ratio - 1).abs() > eps) & m).sum().item() / tot.item(),
            "mean_w": w[m].mean().item(),
            "trunc_frac": ((is_w > C) & m).sum().item() / tot.item() if not naive else 0.0,
            "ratio_mean": ratio[m].mean().item(),
            "tokens": tot.item(),
        }
    return loss, metrics


def reinforce_loss(logp_new: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
                   n_tokens: float | None = None) -> torch.Tensor:
    """REINFORCE with a group baseline, same token normalisation (the on-policy limit of B2, check C4)."""
    mask = mask.to(logp_new.dtype)
    n = mask.sum() if n_tokens is None else n_tokens
    return -(adv.to(logp_new.dtype).unsqueeze(-1) * logp_new * mask).sum() / n


# ------------------------------------------------------------------------------------------- bonus: KTO
def kto_loss(pol: torch.Tensor, ref: torch.Tensor, desirable: torch.Tensor, z0: torch.Tensor,
             beta: float = 0.1, lam_d: float = 1.0, lam_u: float = 1.0):
    """KTO (Ethayarajh et al., 2024; Lec26) on unpaired labels.  pol/ref: SEQUENCE log-probs [B];
    desirable: bool [B] (verifier reward > 0); z0: the reference point, a detached estimate of
    KL(pi_theta || pi_ref) from mismatched (x, y') pairs, clamped at 0 (see kto_reference_point).

        r = log pi(y|x) - log ref(y|x)
        v = lam_d * sigma(beta (r - z0))   if desirable,   lam_u * sigma(beta (z0 - r))   otherwise
        L = mean(lam_y - v)
    """
    r = pol - ref
    lam = torch.where(desirable, torch.full_like(r, lam_d), torch.full_like(r, lam_u))
    v = torch.where(desirable, lam_d * torch.sigmoid(beta * (r - z0)), lam_u * torch.sigmoid(beta * (z0 - r)))
    loss = (lam - v).mean()
    with torch.no_grad():
        d, u = desirable, ~desirable
        metrics = {"loss": loss.item(), "z0": float(z0),
                   "reward_desirable": (beta * r[d]).mean().item() if d.any() else float("nan"),
                   "reward_undesirable": (beta * r[u]).mean().item() if u.any() else float("nan"),
                   "frac_desirable": d.float().mean().item()}
    return loss, metrics


def kto_reference_point(kl_pol: torch.Tensor, kl_ref: torch.Tensor) -> torch.Tensor:
    """z0 = max(0, mean over mismatched pairs of log pi(y'|x) - log ref(y'|x)), no gradient (as in TRL)."""
    return (kl_pol - kl_ref).mean().clamp(min=0).detach()
