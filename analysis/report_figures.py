#!/usr/bin/env python3
"""All required plots and the numbers behind the five analysis questions.

    python analysis/report_figures.py                 # canonical layout (see README "Data layout")
    python analysis/report_figures.py --root data/tiny --runs runs/tiny   # the smoke-test layout

Writes results/plots/*.png and results/analysis.json.  Every figure is skipped (with a message) when
its inputs do not exist yet, so the script can be re-run after each stage.

Figures (the brief's required list):
  fig_rollouts_per_hour.png    naive vs A1 vs A1 + A2 (+ KV variants)            <- results/bench_sampler.csv
  fig_logratio_hist.png        per-token log(pi_old / mu), round 0, truncation at C  <- r0 rollouts + prepass
  fig_train_dpo.png            DPO loss, implicit margin, preference accuracy     <- runs/*dpo*/log.jsonl
  fig_train_pg.png             B2 vs naive: clip fraction, mean w, KL             <- runs/*pg*, *naive*/log.jsonl
  fig_round_reward.png         mean train reward and zero-variance fraction per round
  fig_ess_stale.png            ESS of round-0 data under the round-1 policy (sequence-level vs per-token)
  fig_heldout.png + eval table held-out pass@1 / pass@8 for the six models      <- results/eval/*.json
Bonus figures:
  fig_pass_vs_round.png        held-out pass@1 against round (DPO and B2 lineages; naive / KTO round-1 points)
  fig_train_kto.png            KTO loss, implicit rewards of desirable / undesirable completions, z0
  fig_async_lag_ess.png        asynchronous loop: policy lag of the data used, ESS / N by lag  <- data/async/log.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from analysis import figdata  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402

# reference categorical palette, fixed order; colour follows the entity in every figure
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8c8c8c"
# colour = method (fixed slot order); the round is shown by line style / label, never by a new hue
METHOD_COLOR = {"base": NEUTRAL, "dpo": SLOTS[0], "pg": SLOTS[1], "naive": SLOTS[2], "kto": SLOTS[3], "async": SLOTS[4],
                "async2": SLOTS[4], "sft": SLOTS[5]}
ROUND_STYLE = {"r1": "-", "r2": "--", "r3": ":", "r4": "-."}


def mcolor(name: str) -> str:
    return METHOD_COLOR.get(name.split("-")[0], SLOTS[5])


def mstyle(name: str) -> str:
    return ROUND_STYLE.get(name.split("-")[-1], "-")


MODEL_COLOR = {n: mcolor(n) for n in ("base", "dpo-r1", "pg-r1", "naive-r1", "dpo-r2", "pg-r2")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "text.color": TEXT,
})
OUT: dict = {}


def save(fig, name):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", config.PLOTS_DIR / name)


def skip(what, missing):
    print(f"skip {what}: missing {missing}")


# ------------------------------------------------------------------------------------------- bench
def fig_bench():
    p = config.RESULTS_DIR / "bench_sampler.csv"
    if not p.exists():
        return skip("rollouts per hour", p)
    rows = list(csv.DictReader(p.open()))
    names = list(dict.fromkeys(r["config"] for r in rows))
    vals = [[float(r["rollouts_per_hour"]) for r in rows if r["config"] == n] for n in names]
    mean = [np.mean(v) for v in vals]
    std = [np.std(v) for v in vals]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    others = [n for n in names if n != "naive"]
    colors = [NEUTRAL if n == "naive" else SLOTS[others.index(n) % len(SLOTS)] for n in names]
    y = np.arange(len(names))
    ax.barh(y, mean, xerr=std, color=colors, height=0.55, edgecolor="white", linewidth=2,
            error_kw={"ecolor": TEXT2, "elinewidth": 1})
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    base = mean[names.index("naive")] if "naive" in names else None
    for i, m in enumerate(mean):
        lab = f"{m:,.0f}" + (f"  ({m / base:.1f}x naive)" if base and names[i] != "naive" else "")
        ax.text(m, i, "  " + lab, va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("rollouts per hour (completions, G = 8)")
    ax.set_title("Sampler throughput: naive vs shared prefix (A1) vs + grammar (A2)", loc="left")
    ax.set_xlim(0, max(mean) * 1.45)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_rollouts_per_hour.png")
    lp = config.ROOT / "artifacts" / "laptop"
    if (lp / "bench_sampler.csv").exists():                  # the same benchmark on the laptop (WSL, 8 threads)
        lr = list(csv.DictReader((lp / "bench_sampler.csv").open()))
        OUT["bench_laptop"] = {n: {k: float(np.mean([float(r[k]) for r in lr if r["config"] == n]))
                                   for k in ("rollouts_per_hour", "decode_tok_per_s", "generated_tok_per_s",
                                             "mean_completion_tokens", "peak_rss_gb")}
                               | {"swapped": any(str(r["swapped"]) == "True" for r in lr if r["config"] == n)}
                               for n in dict.fromkeys(r["config"] for r in lr)}
        for f in ("machine.json", "bench_stream.json"):
            if (lp / f).exists():
                OUT["bench_laptop"][f.split(".")[0]] = json.loads((lp / f).read_text())
    OUT["bench"] = {n: {k: float(np.mean([float(r[k]) for r in rows if r["config"] == n]))
                        for k in ("rollouts_per_hour", "prefill_tokens_per_task", "decode_tok_per_s", "peak_rss_gb")}
                    | {"identical_to_naive": next((r["identical_to_naive"] for r in rows if r["config"] == n), "")}
                    for n in names}


# ------------------------------------------------------------------------------------------- Q1
def fig_logratio(root: Path):
    d = figdata.load(root, "q1_r0")
    if d is None:
        return skip("log-ratio histogram", [root / x for x in figdata.SPECS["q1_r0"]])
    masked, unmasked, gstep, _ = d
    x = np.concatenate(masked)
    xu = np.concatenate(unmasked)
    g = np.concatenate(gstep)
    logC = math.log(config.PG["C"])
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    lo, hi = np.percentile(np.concatenate([x, xu]), [0.2, 99.8])
    bins = np.linspace(min(lo, -1), max(hi, logC + 0.2), 121)
    ax.hist(x, bins=bins, color=SLOTS[0], alpha=0.85, label="trainer applies the grammar mask (default)")
    if g.any():
        ax.hist(xu, bins=bins, histtype="step", color=SLOTS[1], linewidth=1.5, label="trainer ignores the mask")
    ax.axvline(logC, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(logC, ax.get_ylim()[1] * 0.92, f"  log C = {logC:.2f}", color=TEXT2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("per-token log(π_old / μ)   (bf16 HF model vs Q4_K_M llama.cpp, round 0)")
    ax.set_ylabel("tokens (log scale)")
    ax.set_title("Quantisation as off-policyness", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig_logratio_hist.png")
    OUT["q1_quantisation"] = {
        "tokens": int(x.size), "mean": float(x.mean()), "std": float(x.std()),
        "mean_abs": float(np.abs(x).mean()), "p01": float(np.percentile(x, 1)), "p99": float(np.percentile(x, 99)),
        "frac_truncated_at_C": float((x > logC).mean()), "C": config.PG["C"],
        "frac_grammar_steps": float(g.mean()),
        "no_trainer_mask": {"mean": float(xu.mean()), "std": float(xu.std()), "frac_truncated_at_C": float((xu > logC).mean()),
                            "mean_on_grammar_steps": float(xu[g].mean()) if g.any() else None,
                            "mean_on_free_text_steps": float(xu[~g].mean()) if (~g).any() else None},
    }


# ------------------------------------------------------------------------------------------- curves
def load_log(run: Path):
    p = run / "log.jsonl"
    return read_jsonl(p) if p.exists() else None


def smooth(v, k=5):
    v = np.asarray(v, float)
    if len(v) < k:
        return v
    return np.convolve(np.pad(v, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def fig_curves(runs: Path):
    dpo = {f"dpo-r{r}": load_log(runs / f"r{r}_dpo") for r in (1, 2, 3, 4)}
    dpo = {n: v for n, v in dpo.items() if v}
    if dpo:
        fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
        for (key, title), ax in zip((("loss", "DPO loss"), ("margin", "implicit reward margin"),
                                     ("accuracy", "preference accuracy")), axs):
            for n, log in dpo.items():
                ax.plot([d["step"] for d in log], smooth([d[key] for d in log]), color=mcolor(n), linestyle=mstyle(n), label=n)
            ax.set_title(title, loc="left")
            ax.set_xlabel("optimiser step")
        axs[0].axhline(math.log(2), color=TEXT2, linestyle=":", linewidth=1)
        axs[0].legend(fontsize=8)
        save(fig, "fig_train_dpo.png")
        OUT["dpo_training"] = {n: {"final_loss": log[-1]["loss"], "final_margin": log[-1]["margin"],
                                   "final_accuracy": log[-1]["accuracy"], "steps": len(log)} for n, log in dpo.items()}
    else:
        skip("DPO curves", runs / "r1_dpo/log.jsonl")
    pg = {n: load_log(runs / d) for d, n in (("r1_pg", "pg-r1"), ("r1_naive", "naive-r1"), ("r2_pg", "pg-r2"),
                                              ("r3_pg", "pg-r3"), ("r1_pg_nostd", "pg-nostd-r1"))}
    pg = {n: v for n, v in pg.items() if v}
    if pg:
        fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
        for (key, title), ax in zip((("clip_frac", "clip fraction"), ("mean_w", "mean w_t"),
                                     ("kl", "KL k3 (π_θ ‖ π_ref)")), axs):
            for n, log in pg.items():
                ax.plot([d["step"] for d in log], smooth([d[key] for d in log]), color=mcolor(n), linestyle=mstyle(n),
                        label=n, alpha=0.6 if "nostd" in n else 1.0)
            ax.set_title(title, loc="left")
            ax.set_xlabel("optimiser step")
        axs[0].legend(fontsize=8)
        save(fig, "fig_train_pg.png")
        OUT["pg_training"] = {n: {"clip_frac_step0": log[0]["clip_frac"], "clip_frac_mean": float(np.mean([d["clip_frac"] for d in log])),
                                  "mean_w": float(np.mean([d["mean_w"] for d in log])), "final_kl": log[-1]["kl"],
                                  "max_grad_norm": max(d["grad_norm"] for d in log), "steps": len(log)} for n, log in pg.items()}
    else:
        skip("PG curves", runs / "r1_pg/log.jsonl")


# ------------------------------------------------------------------------------------------- rounds
def fig_rounds(root: Path):
    st = [(r, json.loads((root / f"r{r}" / "round_stats.json").read_text()))
          for r in range(0, 4) if (root / f"r{r}" / "round_stats.json").exists()]
    if not st:
        return skip("reward per round", root / "r0/round_stats.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5))
    rounds = [r for r, _ in st]
    for ax, key, title in ((axs[0], "mean_train_reward", "mean train reward"),
                           (axs[1], "zero_variance_fraction", "zero-variance fraction (k = 0 or G)")):
        v = [s[key] for _, s in st]
        ax.bar(rounds, v, color=SLOTS[0], width=0.5, edgecolor="white", linewidth=2)
        for r, y in zip(rounds, v):
            ax.text(r, y, f"{y:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(rounds, [f"round {r}" for r in rounds])
        ax.set_ylim(0, max(1e-6, max(v)) * 1.25 if key != "zero_variance_fraction" else 1.05)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    save(fig, "fig_round_reward.png")
    OUT["rounds"] = {f"r{r}": s for r, s in st}
    OUT["q3_data_efficiency"] = {f"r{r}": {"pg_completions_used": s["pg_completions_used"],
                                           "kto_completions_usable": s["tasks"] * s["G"],
                                           "dpo_completions_used": s["dpo_completions_used"], "pairs": s["pairs"],
                                           "completions_total": s["tasks"] * s["G"]} for r, s in st}


# ------------------------------------------------------------------------------------------- Q2
def ess(logw: np.ndarray) -> float:
    logw = logw - logw.max()
    w = np.exp(logw)
    return float(w.sum() ** 2 / (w ** 2).sum() / len(w))


def fig_ess(root: Path):
    stale = figdata.load(root, "stale_r0_under_r1")
    if stale is None:
        return skip("ESS", [root / x for x in figdata.SPECS["stale_r0_under_r1"]])
    C = config.PG["C"]
    out, stats = {}, {}
    for n in ("stale_r0_under_r1", "fresh_r1_under_r1", "stale_r1_under_r2", "fresh_r2_under_r2"):
        d = stale if n == "stale_r0_under_r1" else figdata.load(root, n)
        if d is None:
            continue
        out[n] = d[3]
        lw = np.asarray(d[3])
        stats[n] = {"N": len(lw), "ess_frac_sequence": ess(lw), "log_W_std": float(lw.std())}
        if n.startswith("stale"):
            tok = np.concatenate(d[0])
            w = np.minimum(np.exp(tok), C)
            stats[n].update({"per_token_mean_w": float(w.mean()), "per_token_trunc_frac": float((np.exp(tok) > C).mean()),
                             "per_token_ess_frac": float(w.sum() ** 2 / (w ** 2).sum() / len(w))})
    # the figure shows round 1's pair (the brief's question); round 2's numbers go to analysis.json
    stats_all, out = stats, {n: out[n] for n in ("stale_r0_under_r1", "fresh_r1_under_r1") if n in out}
    stats = {n: stats_all[n] for n in out}
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.7))
    names = list(stats)
    labels = {"stale_r0_under_r1": "stale (round-0 data)", "fresh_r1_under_r1": "fresh (round-1 data)"}
    cols = {"stale_r0_under_r1": SLOTS[1], "fresh_r1_under_r1": SLOTS[0]}
    axs[0].bar(range(len(names)), [stats[n]["ess_frac_sequence"] for n in names], color=[cols[n] for n in names],
               width=0.5, edgecolor="white", linewidth=2)
    axs[0].bar([len(names)], [stats["stale_r0_under_r1"]["per_token_ess_frac"]], color=SLOTS[1], hatch="//",
               edgecolor="white", width=0.5, linewidth=2)
    for i, v in enumerate([stats[n]["ess_frac_sequence"] for n in names] + [stats["stale_r0_under_r1"]["per_token_ess_frac"]]):
        axs[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axs[0].set_xticks(range(len(names) + 1), [labels[n] + "\nsequence W" for n in names] + ["stale\nper-token w (≤C)"], fontsize=7)
    axs[0].set_ylim(0, 1.1)
    axs[0].set_title("ESS / N under π_old = round-1 policy", loc="left")
    axs[0].grid(axis="x", visible=False)
    for n in names:
        axs[1].hist(out[n], bins=40, color=cols[n], alpha=0.75, label=labels[n])
    axs[1].set_xlabel("sequence log W = Σ_t log(π_old / μ)")
    axs[1].set_title("sequence-level log-weights", loc="left")
    axs[1].legend(fontsize=7)
    save(fig, "fig_ess_stale.png")
    OUT["q2_staleness"] = stats_all


# ------------------------------------------------------------------------------------------- held-out
def task_bootstrap(res: dict, names: list, k: str = "pass@1", n_boot: int = 5000, seed: int = 0) -> dict:
    """95% intervals over tasks (the 40 held-out tasks are the unit of sampling), and paired differences
    against the base model on the same resampled tasks."""
    rng = np.random.default_rng(seed)
    ids = [t["task_id"] for t in res["base"]["per_task"]] if "base" in res else None
    out = {}
    for n in names:
        per = {t["task_id"]: t[k] for t in res[n]["per_task"]}
        tids = ids if ids and set(ids) == set(per) else sorted(per)
        v = np.array([per[t] for t in tids])
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        m = v[idx].mean(1)
        rec = {"mean": float(v.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}
        if ids and n != "base" and set(ids) == set(per):
            b = np.array([{t["task_id"]: t[k] for t in res["base"]["per_task"]}[t] for t in tids])
            dm = (v - b)[idx].mean(1)
            rec["minus_base"] = float((v - b).mean())
            rec["minus_base_ci95"] = [float(np.quantile(dm, 0.025)), float(np.quantile(dm, 0.975))]
        out[n] = rec
    return out


def fig_heldout():
    d = config.RESULTS_DIR / "eval"
    res = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")} if d.exists() else {}
    res = {n: r for n, r in res.items() if "per_task" in r and n != "table"}
    if not res:
        return skip("held-out table", d)
    pref = ("base", "dpo-r1", "pg-r1", "naive-r1", "kto-r1", "kto-pairs-r1", "kto-signal-r1", "pgnostd-r1",
            "pg-r1-attn", "sft-r1", "dpo-r2", "pg-r2", "pg-r2-nostale", "dpo-r3", "pg-r3", "async-v12", "async2-v12")
    # the same models re-run (new environment, reproducibility) are in analysis.json:ablations, not in the figure
    order = [n for n in pref if n in res] + sorted(n for n in res if n not in pref and not n.endswith(("twoshot", "-repro", "-env2", "-meta", "-s1", "-s2")))
    boot = {k: task_bootstrap(res, order, k) for k in ("pass@1", "pass@8")}
    fig, axs = plt.subplots(1, 2, figsize=(max(7.5, 0.62 * len(order) * 2), 2.9), sharey=False)
    for ax, k in zip(axs, ("pass@1", "pass@8")):
        v = [res[n][k] for n in order]
        lo = [v[i] - boot[k][n]["ci95"][0] for i, n in enumerate(order)]
        hi = [boot[k][n]["ci95"][1] - v[i] for i, n in enumerate(order)]
        ax.bar(range(len(order)), v, color=[mcolor(n) for n in order], width=0.6, edgecolor="white", linewidth=2)
        ax.errorbar(range(len(order)), v, yerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
        for i, y in enumerate(v):
            ax.text(i + 0.32, y, f"{y:.2f}", ha="left", va="bottom", fontsize=6.5, color=TEXT)
        ax.set_xticks(range(len(order)), order, fontsize=7, rotation=30, ha="right")
        ax.set_ylim(0, min(1.05, max(boot[k][n]["ci95"][1] for n in order) * 1.15 + 0.02))
        ax.set_title(f"held-out {k} (40 tasks × 16 samples; 95% task bootstrap)", loc="left", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    used = list(dict.fromkeys(n.split("-")[0] for n in order))
    labels = {"base": "base", "dpo": "DPO", "pg": "B2", "naive": "naive B2", "kto": "KTO", "async": "async B2", "pgnostd": "B2, no std-norm"}
    axs[1].legend(handles=[Patch(color=METHOD_COLOR.get(m, SLOTS[5]), label=labels.get(m, m)) for m in used], fontsize=7)
    save(fig, "fig_heldout.png")

    def record(n, bt):
        return {"pass@1": res[n]["pass@1"], "pass@8": res[n]["pass@8"], "by_tier": res[n]["by_tier"],
                "format_ok": res[n].get("format_ok"), "length_capped": res[n].get("length_capped"),
                "mean_tokens": res[n].get("mean_tokens"),
                "pass@1_ci95": bt["pass@1"][n]["ci95"], "pass@8_ci95": bt["pass@8"][n]["ci95"],
                "pass@1_minus_base": bt["pass@1"][n].get("minus_base"),
                "pass@1_minus_base_ci95": bt["pass@1"][n].get("minus_base_ci95")}
    OUT["heldout"] = {n: record(n, boot) for n in order}
    # models re-trained after the shared environment changed (R6): the reference points of the late ablations
    rerun = sorted(n for n in res if n.endswith("-env2"))
    if rerun:
        ro = (["base"] if "base" in res else []) + rerun
        rboot = {k: task_bootstrap(res, ro, k) for k in ("pass@1", "pass@8")}
        OUT["heldout_rerun"] = {n: record(n, rboot) for n in rerun}


# ------------------------------------------------------------------------------------------- bonus figures
def fig_pass_vs_round():
    d = config.RESULTS_DIR / "eval"
    res = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")} if d.exists() else {}
    if "base" not in res:
        return skip("pass@1 vs round", d / "base.json")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    out = {}
    for m, lab in (("dpo", "DPO"), ("pg", "B2")):
        xs, ys = [0], [res["base"]["pass@1"]]
        for r in range(1, 6):
            if f"{m}-r{r}" in res:
                xs.append(r)
                ys.append(res[f"{m}-r{r}"]["pass@1"])
        if len(xs) > 1:
            ax.plot(xs, ys, color=METHOD_COLOR[m], marker="o", markersize=5, label=f"{lab} (round {xs[-1]}: {ys[-1]:.3f})")
            out[m] = dict(zip(xs, ys))
    for name, lab, mk in (("naive-r1", "naive B2", "D"), ("kto-r1", "KTO, all labels", "D"),
                          ("kto-signal-r1", "KTO, groups with signal", "^"), ("kto-pairs-r1", "KTO, DPO's completions", "v")):
        if name in res:
            ax.plot([1], [res[name]["pass@1"]], linestyle="none", marker=mk, markersize=6, color=mcolor(name), label=lab)
            out[name.rsplit("-", 1)[0]] = {1: res[name]["pass@1"]}
    ax.set_xlabel("round (0 = base model)")
    ax.set_ylabel("held-out pass@1")
    ax.set_xticks(sorted({x for v in out.values() for x in v} | {0}))
    ax.set_title("Held-out pass@1 against round", loc="left")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig_pass_vs_round.png")
    OUT["bonus_pass_vs_round"] = out


KTO_RUNS = (("r1_kto", "all labels (1,696; 89% undesirable)"), ("r1_kto_signal", "groups with signal (656)"),
            ("r1_kto_pairs", "DPO's pair completions (192)"))


def fig_kto(runs: Path):
    """The three KTO data choices side by side: implicit rewards of desirable and undesirable completions over
    training.  Colour = data choice; line style = desirable (solid) / undesirable (dashed)."""
    logs = {r: load_log(runs / r) for r, _ in KTO_RUNS}
    logs = {r: v for r, v in logs.items() if v}
    if not logs:
        return skip("KTO curves", runs / "r1_kto/log.jsonl")
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
    out = {}
    for i, (r, lab) in enumerate(KTO_RUNS):
        if r not in logs:
            continue
        log, col = logs[r], SLOTS[i]
        x = np.linspace(0, 1, len(log))
        axs[0].plot(x, smooth([d["loss"] for d in log]), color=col, label=lab)
        for key, ls in (("reward_desirable", "-"), ("reward_undesirable", "--")):
            axs[1].plot(x, smooth([d.get(key, float("nan")) for d in log]), color=col, linestyle=ls)
        sm = json.loads((runs / r / "summary.json").read_text()) if (runs / r / "summary.json").exists() else {}
        last = log[-max(1, len(log) // 10):]
        out[r] = {"steps": len(log), "final_loss": log[-1]["loss"],
                  "z0_max": max(d["z0"] for d in log),
                  "reward_desirable_last10pct": float(np.nanmean([d.get("reward_desirable", float("nan")) for d in last])),
                  "reward_undesirable_last10pct": float(np.nanmean([d.get("reward_undesirable", float("nan")) for d in last])),
                  **{k: sm.get(k) for k in ("completions_used", "desirable", "undesirable", "lambda_d", "lambda_u", "kto_data")}}
    axs[0].set_title("KTO loss", loc="left")
    axs[0].legend(fontsize=7, title="KTO data", title_fontsize=7)
    axs[1].set_title("implicit reward β·log π/π_ref (solid: reward 1, dashed: reward 0)", loc="left", fontsize=8.5)
    axs[1].axhline(0, color=NEUTRAL, linewidth=0.8)
    for ax in axs:
        ax.set_xlabel("fraction of training")
    save(fig, "fig_train_kto.png")
    OUT["bonus_kto"] = out


ASYNC_RUNS = (("async", "fixed 16 B2 steps per version"), ("async2", "steps per version from the new data (auto)"))


def fig_async(root: Path):
    """Per asynchronous run: how stale the data was, importance weights by lag, and what the sampler saw per
    policy version (reward, share of completions cut at the token limit)."""
    found = False
    for name, desc in ASYNC_RUNS:
        p = root / name / "log.jsonl"
        if not p.exists():
            continue
        found = True
        recs = read_jsonl(p)
        agg: dict = {}
        for r in recs:
            for L, s in r["lag"].items():
                a = agg.setdefault(int(L), {"n": 0, "ess": 0.0, "w": 0.0, "trunc": 0.0, "age": []})
                n = s["completions"]
                a["n"] += n
                a["ess"] += n * (s["ess_frac_sequence"] if s["ess_frac_sequence"] == s["ess_frac_sequence"] else 0)
                a["w"] += n * s["per_token_mean_w"]
                a["trunc"] += n * s["per_token_trunc_frac"]
                if s.get("mean_age_min") is not None:
                    a["age"].append(s["mean_age_min"])
        lags = sorted(agg)
        vf = config.RESULTS_DIR / "figdata" / f"{name}_versions.json"
        vers = json.loads(vf.read_text()) if vf.exists() else {}
        fig, axs = plt.subplots(1, 3 if vers else 2, figsize=(11 if vers else 7.5, 2.7))
        axs[0].bar(lags, [agg[L]["n"] for L in lags], color=METHOD_COLOR["async"], width=0.6, edgecolor="white", linewidth=2)
        axs[0].set_xlabel("policy lag (versions between sampler and π_old)")
        axs[0].set_ylabel("completions used")
        axs[0].set_title("Policy lag of the training data", loc="left")
        axs[0].grid(axis="x", visible=False)
        axs[1].plot(lags, [agg[L]["ess"] / agg[L]["n"] for L in lags], color=SLOTS[0], marker="o", label="sequence-level W: ESS / N")
        axs[1].plot(lags, [agg[L]["w"] / agg[L]["n"] for L in lags], color=SLOTS[1], marker="s", label="per-token: mean w (≤ C)")
        axs[1].set_xlabel("policy lag")
        axs[1].set_ylim(0, 1.1)
        axs[1].set_title("Importance weights vs lag", loc="left")
        axs[1].legend(fontsize=7, loc="center right")
        for ax in axs[:2]:
            ax.set_xticks(lags)
        if vers:
            vs = sorted(int(v) for v in vers)
            axs[2].plot(vs, [vers[str(v)]["mean_reward"] for v in vs], color=SLOTS[0], marker="o", label="mean reward")
            axs[2].plot(vs, [vers[str(v)]["length_capped"] for v in vs], color=SLOTS[1], marker="s", label="cut at token limit")
            axs[2].set_xlabel("policy version that sampled")
            axs[2].set_ylim(0, max(0.5, max(max(x["mean_reward"], x["length_capped"]) for x in vers.values()) * 1.15))
            axs[2].set_title("What the sampler saw", loc="left")
            axs[2].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"Asynchronous loop: {desc}", x=0.01, ha="left", fontsize=9, color=TEXT2)
        save(fig, f"fig_{name}_lag_ess.png" if name != "async" else "fig_async_lag_ess.png")
        OUT[f"bonus_{name}"] = {
            "setting": desc, "versions": len(recs), "mean_lag": float(np.mean([r["mean_lag"] for r in recs])),
            "steps_total": int(sum(r.get("steps", 0) for r in recs)),
            "by_lag": {str(L): {"completions": agg[L]["n"], "ess_frac_sequence": agg[L]["ess"] / agg[L]["n"],
                                "per_token_mean_w": agg[L]["w"] / agg[L]["n"],
                                "per_token_trunc_frac": agg[L]["trunc"] / agg[L]["n"],
                                "mean_age_min": float(np.mean(agg[L]["age"])) if agg[L]["age"] else None}
                       for L in lags},
            "sampler_by_version": vers}
    if not found:
        skip("async lag / ESS", root / "async" / "log.jsonl")


# ------------------------------------------------------------------------------------------- Q4 family question
def _gguf_bytes() -> float:
    for f in sorted((config.OUTPUT_ROOT / "models" / "gguf").glob(f"BUILD_INFO*{config.MODEL_TAG}*.json")):
        b = json.loads(f.read_text()).get("gguf_quant_bytes")
        if b:
            return float(b)
    return float(config.P1_WEIGHT_BYTES)


def _node_bandwidth() -> tuple[float | None, dict]:
    f = config.OUTPUT_ROOT / "results" / "bench_stream.json"
    if not f.exists():
        return None, {}
    d = json.loads(f.read_text())
    best = max(d["runs"], key=lambda r: r["threads"])
    return best["triad_GBs"] * 1e9, d


def fig_family():
    """Dense family: batched decode is memory-bound, so how much does sampling G sequences together gain over
    G separate runs? Measured on the CPU node that sampled (A1, with and without the unified KV layout),
    against a roofline built from that node's STREAM bandwidth."""
    gs = config.RESULTS_DIR / "bench_gsweep.csv"
    if not gs.exists():
        return skip("G sweep (family question)", gs)
    rows = list(csv.DictReader(gs.open()))
    meas: dict = {}
    for r in rows:
        v = "A1 unified KV" if "unified" in r["config"] else "A1"
        meas.setdefault(v, {}).setdefault(int(r["G"]), []).append(float(r["decode_tok_per_s"]))
    meas = {v: {g: float(np.mean(x)) for g, x in sorted(d.items())} for v, d in meas.items()}
    gen = float(np.mean([float(r["mean_completion_tokens"]) for r in rows]))
    ctx = 600 + gen / 2                                   # prompt + half the generated length, on average
    kv_tok = config.KV_BYTES_PER_TOKEN * (2 if config.ENGINE["kv_f32"] else 1)
    W = _gguf_bytes()
    B, stream = _node_bandwidth()
    Gs = sorted({g for d in meas.values() for g in d})
    pred = lambda bw, G: G * bw / (W + G * ctx * kv_tok)  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0))
    for i, (v, d) in enumerate(meas.items()):
        axs[0].plot(list(d), list(d.values()), marker="o", color=SLOTS[i], label=f"measured, {v}")
        axs[1].plot(list(d), [d[g] / d[min(d)] for g in d], marker="o", color=SLOTS[i], label=f"measured, {v}")
    if B:
        axs[0].plot(Gs, [pred(B, g) for g in Gs], color=TEXT2, linestyle="--", label="roofline, node bandwidth")
        axs[1].plot(Gs, [pred(B, g) / pred(B, 1) for g in Gs], color=TEXT2, linestyle="--", label="roofline")
    axs[1].plot(Gs, Gs, color=NEUTRAL, linestyle=":", label="ideal: G×")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks(Gs, [str(g) for g in Gs])
        ax.set_xlabel("G (sequences decoded together)")
    axs[0].set_title("Decode throughput (tokens/s, all sequences)", loc="left")
    axs[1].set_title("Gain over G separate runs", loc="left")
    axs[0].legend(fontsize=7)
    axs[1].legend(fontsize=7)
    save(fig, "fig_family_gsweep.png")
    OUT["q4_family"] = {
        "node": {k: stream.get(k) for k in ("host", "cpu", "sockets", "allocated_cpus")} if stream else None,
        "node_triad_GBs": B / 1e9 if B else None, "laptop_triad_GBs_P1": config.P1_STREAM_GBS,
        "gguf_bytes": W, "kv_bytes_per_token": kv_tok, "context_tokens": ctx,
        "measured_decode_tok_s": meas,
        "measured_gain_vs_separate": {v: {g: d[g] / d[min(d)] for g in d} for v, d in meas.items()},
        "roofline_node": {g: {"tok_s": pred(B, g), "gain": pred(B, g) / pred(B, 1)} for g in Gs} if B else None,
        "roofline_laptop": {g: {"tok_s": pred(config.P1_STREAM_GBS * 1e9, g)} for g in Gs},
        "note": "decode only (prefill and the shared-prefix saving are in bench_sampler.csv); the roofline reads "
                "the weights once per step plus every sequence's own KV, and ignores compute",
    }


# ------------------------------------------------------------------------------------------- ablations (Q2, Q4, Q5, ...)
def _paired(res: dict, a: str, b: str, k: str = "pass@1", n_boot: int = 5000, seed: int = 1) -> dict | None:
    """b - a over the same held-out tasks, with a 95% bootstrap interval over tasks."""
    if a not in res or b not in res:
        return None
    pa = {t["task_id"]: t[k] for t in res[a]["per_task"]}
    pb = {t["task_id"]: t[k] for t in res[b]["per_task"]}
    ids = sorted(set(pa) & set(pb))
    d = np.array([pb[t] - pa[t] for t in ids])
    m = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"a": a, "b": b, "a_pass@1": float(np.mean([pa[t] for t in ids])), "b_pass@1": float(np.mean([pb[t] for t in ids])),
            "b_minus_a": float(d.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}


def _run(runs: Path, name: str) -> dict:
    d = runs / name
    if not d.exists():
        return {}
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    sm = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    log = load_log(d)
    out = {"trainable_params": cfg.get("trainable_params"), "lora_modules": cfg.get("lora_modules"),
           "steps": sm.get("steps"), "minutes": sm.get("minutes"), "peak_gpu_mem_gb": sm.get("peak_gpu_mem_gb"),
           "completions_used": sm.get("completions_used"), "stale_completions_used": sm.get("stale_completions_used"),
           "groups_with_signal": sm.get("groups_with_signal")}
    if log:
        out.update({"sec_per_step": float(np.mean([x["sec"] for x in log])), "final_kl": log[-1].get("kl"),
                    "mean_clip_frac": float(np.mean([x.get("clip_frac", 0) for x in log])),
                    "mean_w": float(np.mean([x.get("mean_w", 1) for x in log]))})
    return out


def ablations(runs: Path):
    d = config.RESULTS_DIR / "eval"
    res = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")} if d.exists() else {}
    res = {n: r for n, r in res.items() if "per_task" in r}
    if not res:
        return skip("ablations", d)
    pairs = {
        "q2_stale_data_round2": ("pg-r2-nostale", "pg-r2-env2", "r2_pg_nostale", "r2_pg_env2"),
        "q4_lora_targets": ("pg-r1-attn", "pg-r1-env2", "r1_pg_attn", "r1_pg_env2"),
        "q5_std_norm": ("pgnostd-r1", "pg-r1", "r1_pg_nostd", "r1_pg"),
        "naive_vs_b2_round1": ("naive-r1", "pg-r1", "r1_naive", "r1_pg"),
        "env_change_round1": ("pg-r1", "pg-r1-env2", "r1_pg", "r1_pg_env2"),
        "env_change_round2": ("pg-r2", "pg-r2-env2", "r2_pg", "r2_pg_env2"),
        "sft_vs_b2_round1": ("sft-r1", "pg-r1", None, "r1_pg"),
        "sft_vs_dpo_round1": ("sft-r1", "dpo-r1", None, "r1_dpo"),
    }
    out = {}
    for k, (a, b, ra, rb) in pairs.items():
        p = _paired(res, a, b)
        if p is None:
            continue
        out[k] = {**p, "runs": {a: _run(runs, ra) if ra else None, b: _run(runs, rb) if rb else None}}
    sft = runs / "sft_r1" / "summary.json"
    if sft.exists():
        out["sft_run"] = json.loads(sft.read_text())
    # held-out evaluations repeated from scratch (same seeds): do the per-task results repeat?
    #   -repro: the same GGUF again;  -meta: the GGUF built from Meta's official files instead of the mirror's
    for suffix, key in (("-repro", "reproducibility_rerun"), ("-meta", "official_checkpoint_rerun")):
        rep = {}
        for n in sorted(x for x in res if not x.endswith(("-repro", "-meta", "-env2", "twoshot", "-s1", "-s2"))):
            if f"{n}{suffix}" in res:
                a = {t["task_id"]: (t["pass@1"], t["pass@8"]) for t in res[n]["per_task"]}
                b = {t["task_id"]: (t["pass@1"], t["pass@8"]) for t in res[f"{n}{suffix}"]["per_task"]}
                same = sum(a[t] == b.get(t) for t in a)
                rep[n] = {"tasks": len(a), "identical_tasks": same,
                          "pass@1": [res[n]["pass@1"], res[f"{n}{suffix}"]["pass@1"]],
                          "pass@8": [res[n]["pass@8"], res[f"{n}{suffix}"]["pass@8"]]}
        if rep:
            out[key] = rep
    # the required naive ablation over three training seeds, all in the new environment (R6):
    # seed 0 = the -env2 re-runs, seeds 1-2 = -s1, -s2; paired per seed, and pooled (per-task mean over seeds)
    seeds = [("pg-r1-env2", "naive-r1-env2"), ("pg-r1-s1", "naive-r1-s1"), ("pg-r1-s2", "naive-r1-s2")]
    seeds = [(b, a) for b, a in seeds if b in res and a in res]
    if len(seeds) >= 2:
        per_seed = [_paired(res, a, b) for b, a in seeds]
        ids = sorted({t["task_id"] for t in res[seeds[0][0]]["per_task"]})
        pool = lambda names: {t: np.mean([next(x["pass@1"] for x in res[n]["per_task"] if x["task_id"] == t)  # noqa: E731
                                           for n in names]) for t in ids}
        pb, pa = pool([b for b, _ in seeds]), pool([a for _, a in seeds])
        d = np.array([pb[t] - pa[t] for t in ids])
        m = d[np.random.default_rng(1).integers(0, len(d), size=(5000, len(d)))].mean(1)
        out["naive_vs_b2_seeds"] = {
            "seeds": len(seeds), "pairs": [{"b2": b, "naive": a} for b, a in seeds],
            "b2_pass@1": [res[b]["pass@1"] for b, _ in seeds], "naive_pass@1": [res[a]["pass@1"] for _, a in seeds],
            "per_seed_b_minus_a": [p["b_minus_a"] for p in per_seed], "per_seed_ci95": [p["ci95"] for p in per_seed],
            "pooled": {"a": "naive (mean over seeds)", "b": "B2 (mean over seeds)", "b_minus_a": float(d.mean()),
                       "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))],
                       "a_pass@1": float(np.mean(list(pa.values()))), "b_pass@1": float(np.mean(list(pb.values())))},
            "runs": {n: _run(runs, r) for n, r in (("pg-r1-s1", "r1_pg_s1"), ("pg-r1-s2", "r1_pg_s2"),
                                                   ("naive-r1-env2", "r1_naive_env2"), ("naive-r1-s1", "r1_naive_s1"),
                                                   ("naive-r1-s2", "r1_naive_s2"))}}
    OUT["ablations"] = out
    # one figure: each comparison as a paired difference with its interval
    keys = [k for k in pairs if k in out]
    if keys:
        fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(keys) + 0.9))
        for i, k in enumerate(keys):
            o = out[k]
            ax.errorbar([o["b_minus_a"]], [i], xerr=[[o["b_minus_a"] - o["ci95"][0]], [o["ci95"][1] - o["b_minus_a"]]],
                        fmt="o", color=SLOTS[1], ecolor=TEXT2, capsize=3)
            ax.text(o["ci95"][1] + 0.01, i, f"{o['b']} − {o['a']}: {o['b_minus_a']:+.3f}", va="center", fontsize=7, color=TEXT)
        ax.axvline(0, color=NEUTRAL, linewidth=0.8)
        ax.set_yticks(range(len(keys)), [k.replace("_", " ") for k in keys], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("difference in held-out pass@1 (95% bootstrap over tasks)")
        ax.set_title("Ablations: paired differences on the same 40 held-out tasks", loc="left")
        ax.grid(axis="y", visible=False)
        save(fig, "fig_ablations.png")


# ------------------------------------------------------------------------------------------- Q4 roofline
def roofline():
    """Batched decode reads the weights once per step: predicted tokens/s by G, with the bandwidth of the node
    that sampled when it has been measured (results/bench_stream.json), else the Project 1 laptop's."""
    Bn, _ = _node_bandwidth()
    B = Bn or config.P1_STREAM_GBS * 1e9
    W = _gguf_bytes()
    kv_tok = config.KV_BYTES_PER_TOKEN * (2 if config.ENGINE["kv_f32"] else 1)
    ctx = 600 + 150                                       # shared prefix + typical generated length
    rows = {}
    for G in (1, 2, 4, 8, 16):
        bytes_step = W + G * ctx * kv_tok                   # weights once + every sequence's own KV
        rows[G] = {"tokens_per_s_pred": G * B / bytes_step, "speedup_vs_G1": (G * B / bytes_step) / (B / (W + ctx * kv_tok))}
    OUT["q4_roofline_prediction"] = {"stream_GBs": B / 1e9, "bandwidth_source": "node STREAM triad" if Bn else "Project 1 laptop",
                                     "weight_GB": W / 1e9,
                                     "kv_bytes_per_token": kv_tok, "context_tokens": ctx, "by_G": rows,
                                     "note": "upper bound: ignores compute, the 128k-wide softmax per sequence and "
                                             "the grammar mask; compare with results/bench_sampler.csv"}


def compare_1b_3b():
    """Bonus 3B: one table next to the 1B results (run without RL_MODEL after both analyses exist)."""
    base = config.OUTPUT_ROOT / "results"
    a1, a3 = base / "analysis.json", base / "3b" / "analysis.json"
    if config.MODEL != "1b" or not (a1.exists() and a3.exists()):
        return skip("1B vs 3B comparison", [a1, a3])
    A = {"1B (bf16 + LoRA)": json.loads(a1.read_text()), "3B (NF4 + QLoRA)": json.loads(a3.read_text())}
    lines = ["| | " + " | ".join(A) + " |", "|---" * (len(A) + 1) + "|"]

    def row(name, f):
        vals = []
        for a in A.values():
            try:
                v = f(a)
                vals.append(f"{v:.3f}" if isinstance(v, float) else str(v))
            except Exception:
                vals.append("-")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    row("sd of log(π_old/μ), round 0", lambda a: a["q1_quantisation"]["std"])
    row("mean \\|log(π_old/μ)\\|", lambda a: a["q1_quantisation"]["mean_abs"])
    row("fraction truncated at C", lambda a: a["q1_quantisation"]["frac_truncated_at_C"])
    for m in ("base", "dpo-r1", "pg-r1"):
        row(f"held-out pass@1 {m}", lambda a, m=m: a["heldout"][m]["pass@1"])
        row(f"held-out pass@8 {m}", lambda a, m=m: a["heldout"][m]["pass@8"])
    row("sampler rollouts/h (A1+A2)", lambda a: a["bench"]["A1+A2"]["rollouts_per_hour"])
    row("peak RSS GB (A1+A2)", lambda a: a["bench"]["A1+A2"]["peak_rss_gb"])
    (base / "compare_1b_3b.md").write_text("\n".join(lines) + "\n")
    print("wrote", base / "compare_1b_3b.md")


def c5_by_base():
    """C5 for the round-1 B2 adapter on three bases: Q4_K_M (the brief's path A), Q8_0 and BF16."""
    rows = {}
    for tag, label in (("", "Q4_K_M"), ("_q8", "Q8_0"), ("_bf16", "BF16")):
        f = config.RESULTS_DIR / "checks" / f"c5_roundtrip_r1_pg{tag}.json"
        if f.exists():
            d = json.loads(f.read_text())
            rows[label] = {"greedy_exact_agreement": d["greedy_exact_agreement"],
                           "control_without_adapter": d["control_without_adapter"]["greedy_exact_agreement"],
                           "mean_common_prefix_frac": d["mean_common_prefix_frac"],
                           "adapter_effect_corr": d["adapter_effect"]["corr_llama_vs_hf"],
                           "engine_gap_with_adapter": d["adapter_effect"]["engine_gap_with_adapter"],
                           "ppl_llama_adapter": d["perplexity_on_heldout_gold"]["llama_adapter"],
                           "ppl_hf_merged": d["perplexity_on_heldout_gold"]["hf_merged"]}
    if rows:
        OUT["c5_by_base"] = rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.DATA_DIR))
    ap.add_argument("--runs", default=str(config.RUNS_DIR))
    args = ap.parse_args()
    root, runs = Path(args.root), Path(args.runs)
    fig_bench()
    fig_logratio(root)
    fig_curves(runs)
    fig_rounds(root)
    fig_ess(root)
    fig_heldout()
    fig_pass_vs_round()
    fig_kto(runs)
    fig_async(root)
    fig_family()
    ablations(runs)
    c5_by_base()
    roofline()
    compare_1b_3b()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "analysis.json").write_text(json.dumps(OUT, indent=1, default=float))
    print("wrote", config.RESULTS_DIR / "analysis.json")


if __name__ == "__main__":
    main()
