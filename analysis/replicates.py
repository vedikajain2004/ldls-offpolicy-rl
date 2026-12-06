#!/usr/bin/env python3
"""Replicates (README: replicates): the held-out results averaged over independent runs of the whole pipeline.

Replicate 0 is the main run, replicates 1 and 2 are rl-rep1 and rl-rep2 (rudra/make_replicate.sh): the same code,
settings, evaluation tasks and seeds, except the sampler seeds of the training data.  One run is one draw, so
every model's pass@1 and every comparison is reported as the mean over replicates, the per-replicate values, the
sample sd and a t interval over replicates (n - 1 degrees of freedom; with 3 replicates it is wide on purpose:
it includes everything that changes from one run of the pipeline to the next, not only the 40 evaluation tasks).

    python analysis/replicates.py --rep artifacts/final --rep artifacts/replicates/rep1 --rep artifacts/replicates/rep2

Each --rep is an output root (results/, data/, runs/ as the laptop worker exports them).  The base model's
evaluation is identical in every replicate (no training data involved), so it is read from the first root.
Writes results/replicates.json and results/replicates.md under the first root (or --out).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# 97.5% quantile of Student's t for df = 1..10 (no scipy needed)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

MODELS_1B = [  # (eval name, label)
    ("base", "base model"),
    ("dpo-r1", "DPO, round 1"), ("pg-r1", "B2, round 1"), ("naive-r1", "naive B2, round 1"),
    ("dpo-r2", "DPO, round 2"), ("pg-r2", "B2, round 2"), ("pg-r2-nostale", "B2 round 2, no stale data"),
    ("dpo-r3", "DPO, round 3"), ("pg-r3", "B2, round 3"),
    ("kto-r1", "KTO, all labels"), ("kto-signal-r1", "KTO, B2's data"), ("kto-pairs-r1", "KTO, DPO's data"),
    ("sft-r1", "SFT (Bhaskera), round 0 data"), ("pgnostd-r1", "B2 without std-norm"),
    ("pg-r1-attn", "B2, LoRA on q,k,v,o"),
    ("async-v12", "async run 1 (16 steps/version)"), ("async2-v12", "async run 2 (steps from data)"),
]
MODELS_3B = [("base", "3B base model"), ("dpo-r1", "3B DPO, round 1"), ("pg-r1", "3B B2, round 1")]

# (b, a, label): b - a, paired over the same 40 held-out tasks within each replicate
COMPARISONS = [
    ("pg-r1", "naive-r1", "B2 − naive B2, round 1"),
    ("dpo-r1", "pg-r1", "DPO − B2, round 1"),
    ("dpo-r2", "pg-r2", "DPO − B2, round 2"),
    ("dpo-r3", "pg-r3", "DPO − B2, round 3"),
    ("pg-r2", "pg-r1", "B2 round 2 − round 1"),
    ("pg-r3", "pg-r1", "B2 round 3 − round 1"),
    ("dpo-r3", "dpo-r1", "DPO round 3 − round 1"),
    ("pg-r2", "pg-r2-nostale", "B2 round 2 with − without stale data"),
    ("pg-r1", "pg-r1-attn", "LoRA on all 7 projections − attention only"),
    ("pg-r1", "pgnostd-r1", "B2 with − without std-normalisation"),
    ("pg-r1", "sft-r1", "B2 − SFT (round 1)"),
    ("dpo-r1", "sft-r1", "DPO − SFT (round 1)"),
    ("kto-pairs-r1", "dpo-r1", "KTO − DPO on DPO's completions"),
    ("kto-signal-r1", "pg-r1", "KTO on B2's data − B2"),
    ("kto-signal-r1", "kto-r1", "KTO on B2's data − KTO on all labels"),
    ("async2-v12", "pg-r2", "async run 2 − B2 round 2"),
    ("async2-v12", "async-v12", "async run 2 − async run 1"),
    ("pg-r1", "base", "B2 round 1 − base"),
    ("dpo-r1", "base", "DPO round 1 − base"),
]
COMPARISONS_3B = [("pg-r1", "dpo-r1", "3B: B2 − DPO"), ("pg-r1", "base", "3B: B2 − base"),
                  ("dpo-r1", "base", "3B: DPO − base")]
ROUND_KEYS = ("mean_train_reward", "zero_variance_fraction", "keep_tasks", "pairs")


def load_eval(root: Path, sub: str, name: str) -> dict | None:
    f = root / "results" / sub / "eval" / f"{name}.json" if sub else root / "results" / "eval" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def summary(vals: list) -> dict:
    v = np.array([x for x in vals if x is not None], dtype=float)
    n = len(v)
    out = {"n": n, "values": [None if x is None else round(float(x), 4) for x in vals]}
    if n == 0:
        return out
    out["mean"] = round(float(v.mean()), 4)
    if n >= 2:
        sd = float(v.std(ddof=1))
        h = T975.get(n - 1, 1.96) * sd / math.sqrt(n)
        out.update(sd=round(sd, 4), ci95=[round(float(v.mean() - h), 4), round(float(v.mean() + h), 4)],
                   min=round(float(v.min()), 4), max=round(float(v.max()), 4))
    return out


def per_task(res: dict, k: str = "pass@1") -> dict:
    return {t["task_id"]: t[k] for t in res["per_task"]}


def paired(b: dict | None, a: dict | None, k: str = "pass@1") -> dict | None:
    """b - a within one replicate, over the tasks both evaluated (all 40), with a 95% task bootstrap."""
    if not b or not a:
        return None
    pb, pa = per_task(b, k), per_task(a, k)
    ids = sorted(set(pb) & set(pa))
    d = np.array([pb[i] - pa[i] for i in ids])
    rng = np.random.default_rng(1)
    boot = d[rng.integers(0, len(d), size=(5000, len(d)))].mean(axis=1)
    return {"diff": round(float(d.mean()), 4), "task_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                                                             round(float(np.percentile(boot, 97.5)), 4)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", action="append", required=True, help="output root of one replicate (main run first)")
    ap.add_argument("--out", help="folder for replicates.json and replicates.md (default: <first root>/results)")
    args = ap.parse_args()
    roots = [Path(r) for r in args.rep]
    repo = Path(__file__).resolve().parent.parent

    def shown(r: Path) -> str:              # a path inside the repository is recorded relative to it
        try:
            return str(r.resolve().relative_to(repo))
        except ValueError:
            return str(r)
    out = {"replicates": [shown(r) for r in roots], "note": __doc__.split("\n\n")[1].replace("\n", " ")}

    for sub, models, comps in (("", MODELS_1B, COMPARISONS), ("3b", MODELS_3B, COMPARISONS_3B)):
        key = sub or "1b"
        ev = {name: [load_eval(roots[0] if name == "base" else r, sub, name) for r in roots] for name, _ in models}
        out[key] = {"models": {}, "comparisons": {}}
        for name, label in models:
            rs = ev[name][:1] if name == "base" else ev[name]     # the base model: one evaluation, the same everywhere
            out[key]["models"][name] = {"label": label, **{
                k: summary([r[k] if r else None for r in rs]) for k in ("pass@1", "pass@8", "format_ok", "length_capped")},
                **{f"tier{t}": summary([r["by_tier"][str(t)]["pass@1"] if r and str(t) in r.get("by_tier", {}) else None
                                        for r in rs]) for t in (1, 2, 3, 4)}}
        for b, a, label in comps:
            within = [paired(ev[b][i], ev[a][i]) for i in range(len(roots))]
            diffs = [w["diff"] if w else None for w in within]
            s = summary(diffs)
            s.update(label=label, b=b, a=a, within=within,
                     positive=sum(1 for x in diffs if x is not None and x > 0),
                     negative=sum(1 for x in diffs if x is not None and x < 0))
            out[key]["comparisons"][f"{b}|{a}"] = s

    rounds = {}
    for sub, rs in (("", ("r0", "r1", "r2")), ("3b", ("r0",))):
        for rd in rs:
            vals = []
            for r in roots:
                f = r / "data" / sub / rd / "round_stats.json" if sub else r / "data" / rd / "round_stats.json"
                vals.append(json.loads(f.read_text()) if f.exists() else None)
            rounds[f"{sub + '/' if sub else ''}{rd}"] = {k: summary([v.get(k) if v else None for v in vals])
                                                         for k in ROUND_KEYS}
    out["rounds"] = rounds

    res = Path(args.out) if args.out else roots[0] / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "replicates.json").write_text(json.dumps(out, indent=1))

    def fmt(s: dict) -> str:
        if "mean" not in s:
            return "–"
        counts = all(x is None or float(x).is_integer() and abs(x) > 1 for x in s["values"])   # pairs, groups
        f = (lambda v: f"{v:.0f}") if counts else (lambda v: f"{v:.3f}")
        vals = " / ".join("–" if x is None else f(x) for x in s["values"])
        m = f"{s['mean']:.1f}" if counts else f"{s['mean']:.3f}"
        return f"{m} ({vals})" + (f" [{f(s['ci95'][0])}, {f(s['ci95'][1])}]" if "ci95" in s and not counts else "")

    lines = [f"# Replicates ({len(roots)} runs of the pipeline)", "",
             "Mean (replicate 0 / 1 / 2) [95% t interval over replicates].", "",
             "| model | pass@1 | pass@8 |", "|---|---|---|"]
    for key in ("1b", "3b"):
        for name, m in out[key]["models"].items():
            lines.append(f"| {m['label']} | {fmt(m['pass@1'])} | {fmt(m['pass@8'])} |")
    lines += ["", "| comparison (b − a, paired over the 40 tasks) | mean (per replicate) [95% t interval] | b > a in |",
              "|---|---|---|"]
    for key in ("1b", "3b"):
        for c in out[key]["comparisons"].values():
            lines.append(f"| {c['label']} | {fmt(c)} | {c['positive']}/{c['n']} |")
    lines += ["", "| round | mean train reward | zero-variance groups | groups with signal | DPO pairs |",
              "|---|---|---|---|---|"]
    for rd, r in rounds.items():
        lines.append(f"| {rd} | " + " | ".join(fmt(r[k]) for k in ROUND_KEYS) + " |")
    (res / "replicates.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {res / 'replicates.json'} and {res / 'replicates.md'}")


if __name__ == "__main__":
    main()
