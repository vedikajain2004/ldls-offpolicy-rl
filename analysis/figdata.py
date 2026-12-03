#!/usr/bin/env python3
"""Compact inputs for the figures that need rollouts + prepass log-probs (Q1 histogram, Q2 staleness / ESS).

Rollout files and prepass tensors are tens of MB per round and stay on Rudra; the figures only need the
per-token log(pi_old / mu) of each completion.  This script (numpy + torch, no matplotlib, so it runs in the
shared environment as a CPU job) writes them to results/figdata/<name>.npz, which rudra/pack_results.sh
carries to GitHub.  analysis/report_figures.py uses the raw files when they exist and these files otherwise.

    python analysis/figdata.py            # every pair whose inputs exist
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.data import completion_key  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402

# name -> (rollouts, prepass), relative to the data root.  Q1: round-0 data under the base model (pi_old =
# pi_ref).  Q2: each round's data and the previous round's data under the policy that sampled the next round.
SPECS = {
    "q1_r0": ("r0/rollouts.jsonl", "r0/prepass_base.pt"),
    "stale_r0_under_r1": ("r0/rollouts.jsonl", "r1/prepass_r1.pt"),
    "fresh_r1_under_r1": ("r1/rollouts.jsonl", "r1/prepass_r1.pt"),
    "stale_r1_under_r2": ("r1/rollouts.jsonl", "r2/prepass_r2.pt"),
    "fresh_r2_under_r2": ("r2/rollouts.jsonl", "r2/prepass_r2.pt"),
}


def token_logratios(rollouts: Path, prepass: Path, which: str = "old"):
    """Per completion: masked and unmasked log(pi_which / mu) per token, grammar-step flags, sequence sum."""
    import torch
    pre = torch.load(prepass, weights_only=False)["lp"]
    masked, unmasked, grammar_step, seq_sum = [], [], [], []
    for ri, r in enumerate(read_jsonl(rollouts)):
        for ci, mu in enumerate(r["behavior_logprobs"]):
            k = completion_key(rollouts, ri, ci)
            if k not in pre or not mu:
                continue
            o, ou = pre[k][which].numpy(), pre[k][which + "_un"].numpy()
            mu = np.asarray(mu)
            masked.append(o - mu)
            unmasked.append(ou - mu)
            m = r.get("mask_ids", [None] * len(r["behavior_logprobs"]))[ci]
            grammar_step.append(np.asarray(m) >= 0 if m is not None else np.zeros(len(mu), bool))
            seq_sum.append(float((o - mu).sum()))
    return masked, unmasked, grammar_step, seq_sum


def _path(name: str) -> Path:
    return config.RESULTS_DIR / "figdata" / f"{name}.npz"


def save(name: str, data) -> Path:
    masked, unmasked, g, seq_sum = data
    p = _path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, masked=np.concatenate(masked).astype(np.float32),
                        unmasked=np.concatenate(unmasked).astype(np.float32), grammar=np.concatenate(g),
                        lens=np.array([len(x) for x in masked], np.int32), seq_sum=np.array(seq_sum, np.float64))
    return p


def load(root: Path, name: str):
    """The tuple token_logratios returns, from the raw files if present, else from results/figdata."""
    ro, pp = (root / x for x in SPECS[name])
    if ro.exists() and pp.exists():
        return token_logratios(ro, pp)
    p = _path(name)
    if not p.exists():
        return None
    z = np.load(p)
    cut = np.cumsum(z["lens"])[:-1]
    return (np.split(z["masked"], cut), np.split(z["unmasked"], cut), np.split(z["grammar"], cut),
            list(z["seq_sum"]))


def async_versions(root: Path, name: str) -> Path | None:
    """Per policy version of an asynchronous run: what the sampler saw (mean reward, length-capped share, mean
    completion tokens), from the chunk files, which stay on Rudra."""
    import collections
    import json
    d = root / name / "rollouts"
    if not d.exists():
        return None
    acc = collections.defaultdict(lambda: {"completions": 0, "reward": 0.0, "length_capped": 0, "tokens": 0})
    for f in sorted(d.glob("chunk_*.jsonl")):
        for r in read_jsonl(f):
            v = int(r["sampler"].get("policy_version", 0))
            a = acc[v]
            a["completions"] += len(r["rewards"])
            a["reward"] += sum(r["rewards"])
            a["length_capped"] += sum(x == "length" for x in r["finish_reasons"])
            a["tokens"] += sum(len(t) for t in r["token_ids"])
    out = {str(v): {"completions": a["completions"], "mean_reward": a["reward"] / a["completions"],
                    "length_capped": a["length_capped"] / a["completions"], "mean_tokens": a["tokens"] / a["completions"]}
           for v, a in sorted(acc.items())}
    p = config.RESULTS_DIR / "figdata" / f"{name}_versions.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return p


def main() -> None:
    root = config.DATA_DIR
    for name in ("async", "async2"):
        p = async_versions(root, name)
        print(f"{name}: {p if p else 'skipped (no chunks)'}")
    for name, (ro, pp) in SPECS.items():
        if (root / ro).exists() and (root / pp).exists():
            p = save(name, token_logratios(root / ro, root / pp))
            print(f"{name}: {p} ({p.stat().st_size / 1e3:.0f} kB)")
        else:
            print(f"{name}: skipped (missing {root / ro} or {root / pp})")


if __name__ == "__main__":
    main()
