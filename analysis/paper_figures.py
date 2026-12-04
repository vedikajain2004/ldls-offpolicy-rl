#!/usr/bin/env python3
"""Figures and tables for the 4-page report (report/), drawn at IEEE column / page width as vector PDFs.

Same sources as analysis/report_figures.py (run that first: it writes results/analysis.json), so off Rudra:

    RL_OUTPUT_ROOT=artifacts/rudra python analysis/report_figures.py
    RL_OUTPUT_ROOT=artifacts/rudra python analysis/paper_figures.py      # -> report/figures/, report/tables/

Fig. 1 sampler: rollouts/hour by configuration; decode throughput and gain against G (family question)
Fig. 2 off-policyness: log(pi_old/mu) at round 0; ESS of stale and fresh data; asynchronous lag
Fig. 3 training curves: DPO loss, margin, accuracy; B2 clip fraction, mean w_t, KL
Fig. 4 results: train reward and zero-variance per round; held-out pass@1 against round; ablations
Table: held-out pass@1 / pass@8 (report/tables/heldout.tex)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import figdata  # noqa: E402
from analysis import report_figures as rf  # noqa: E402  (palette, helpers, matplotlib setup)
import config  # noqa: E402

plt = rf.plt
SLIDES = "--slides" in sys.argv          # the same figures at slide size (talk/figures/*.png, bigger text)
OUTD = config.ROOT / ("talk" if SLIDES else "report") / "figures"
TABD = config.ROOT / "report" / "tables"
COL, FULL, HS = (4.4, 9.2, 1.5) if SLIDES else (3.45, 7.16, 1.0)     # widths (in) and height scale
EXT = ".png" if SLIDES else ".pdf"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "lines.linewidth": 1.3, "axes.titlepad": 3,
                     "savefig.dpi": 300, "pdf.fonttype": 42})
if SLIDES:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8, "lines.linewidth": 1.6, "savefig.dpi": 220})
S, TEXT, TEXT2, NEUTRAL = rf.SLOTS, rf.TEXT, rf.TEXT2, rf.NEUTRAL
AN = json.loads((config.RESULTS_DIR / "analysis.json").read_text())


def save(fig, name):
    name = name.replace(".pdf", EXT)
    OUTD.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUTD / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUTD / name)


FS = 1.35 if SLIDES else 1.0                 # scale for the hard-coded annotation sizes


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left")


# ------------------------------------------------------------------------------------------------ Fig. 1
def fig_sampler():
    rows = list(csv.DictReader((config.RESULTS_DIR / "bench_sampler.csv").open()))
    names = ["naive", "A1", "A1+A2", "A1+A2 unified"]
    lab = {"naive": "naive (G runs)", "A1": "A1 shared prefix", "A1+A2": "A1 + A2 grammar", "A1+A2 unified": "A1 + A2, unified KV"}
    gs = config.RESULTS_DIR / "bench_gsweep.csv"
    fig, axs = plt.subplots(1, 3 if gs.exists() else 1, figsize=(FULL if gs.exists() else COL, 1.75 * HS),
                            gridspec_kw={"width_ratios": [1.25, 1, 1]} if gs.exists() else None)
    axs = np.atleast_1d(axs)
    ax = axs[0]
    lp = config.ROOT / "artifacts" / "laptop" / "bench_sampler.csv"         # the same benchmark on the laptop (WSL)
    lrows = list(csv.DictReader(lp.open())) if lp.exists() else []
    cols = [NEUTRAL, S[0], S[1], S[2]]
    y = np.arange(len(names))
    sets = [("Rudra node, 48 threads", rows, 0.0)] + ([("laptop, 8 threads", lrows, 0.36)] if lrows else [])
    hgt = 0.6 if len(sets) == 1 else 0.34
    xmax = 0
    for j, (setname, rr, off) in enumerate(sets):
        m = [np.mean([float(r["rollouts_per_hour"]) for r in rr if r["config"] == n]) for n in names]
        sd = [np.std([float(r["rollouts_per_hour"]) for r in rr if r["config"] == n]) for n in names]
        yy = y - (0.18 if len(sets) > 1 else 0) + off
        ax.barh(yy, m, xerr=sd, color=cols, height=hgt, edgecolor="white", linewidth=1.0, hatch="////" if j else None,
                alpha=0.55 if j else 1.0, error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 1.2})
        for i, v in enumerate(m):
            ax.text(v + sd[i], yy[i], f" {v:,.0f}" + (f" ({v / m[0]:.1f}×)" if i else ""), va="center",
                    fontsize=(6.3 if len(sets) == 1 else 5.4) * FS, color=TEXT)
        xmax = max(xmax, max(m))
    if len(sets) > 1:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=NEUTRAL, label=sets[0][0]),
                           Patch(facecolor=NEUTRAL, alpha=0.55, hatch="////", label=sets[1][0])],
                  loc="upper right", frameon=False, fontsize=5.4 * FS)
    ax.set_yticks(y, [lab[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.6)
    ax.set_xlabel("rollouts per hour (G = 8)")
    ax.grid(axis="y", visible=False)
    panel(ax, "a", "Sampler throughput")
    if gs.exists():
        g = list(csv.DictReader(gs.open()))
        fam = AN.get("q4_family") or {}
        for i, (v, key) in enumerate((("A1", "A1 G="), ("A1, unified KV", "A1 unified G="))):
            Gs = sorted({int(r["G"]) for r in g if r["config"].startswith(key)})
            tp = {G: [float(r["decode_tok_per_s"]) for r in g if r["config"] == f"{key}{G}"] for G in Gs}
            mm = np.array([np.mean(tp[G]) for G in Gs])
            ss = np.array([np.std(tp[G]) for G in Gs])
            axs[1].errorbar(Gs, mm, yerr=ss, marker="o", ms=3, color=S[i], label=v, capsize=1.5, elinewidth=0.8)
            axs[2].plot(Gs, mm / mm[0], marker="o", ms=3, color=S[i], label=v)
        roof = fam.get("roofline_node") or {}
        if roof:
            Gr = sorted(int(k) for k in roof)
            axs[1].plot(Gr, [roof[str(G)]["tok_s"] if str(G) in roof else roof[G]["tok_s"] for G in Gr], color=TEXT2,
                        linestyle="--", label=f"roofline ({fam['node_triad_GBs']:.0f} GB/s)")
            axs[2].plot(Gr, [roof[str(G)]["gain"] if str(G) in roof else roof[G]["gain"] for G in Gr], color=TEXT2,
                        linestyle="--", label="roofline")
        Gall = sorted({int(r["G"]) for r in g})
        axs[2].plot(Gall, Gall, color=NEUTRAL, linestyle=":", label="ideal (G×)")
        axs[1].set_yscale("log")
        axs[1].set_ylabel("decode tokens/s (all seqs)")
        axs[2].set_ylabel("gain over G separate runs")
        for ax in axs[1:]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(Gall, [str(x) for x in Gall])
            ax.set_xlabel("G (sequences decoded together)")
            ax.legend(loc="upper left", frameon=False)
        panel(axs[1], "b", "Decode throughput vs G")
        panel(axs[2], "c", "Gain from batching (family question)")
    save(fig, "fig1_sampler.pdf")


# ------------------------------------------------------------------------------------------------ Fig. 2
def fig_offpolicy():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.8 * HS), gridspec_kw={"width_ratios": [1.15, 1.1, 1]})
    d = figdata.load(config.DATA_DIR, "q1_r0")
    ax = axs[0]
    if d is not None:
        masked, unmasked = np.concatenate(d[0]), np.concatenate(d[1])
        bins = np.linspace(-18, 4.5, 181)
        ax.hist(masked, bins=bins, color=S[0], alpha=0.35, histtype="stepfilled", label="mask in trainer (B2)")
        ax.hist(masked, bins=bins, color=S[0], histtype="step", linewidth=0.9)
        ax.hist(unmasked, bins=bins, color=S[1], histtype="step", linewidth=1.0, label="no mask in trainer")
        ax.axvline(np.log(config.PG["C"]), color=TEXT2, linestyle="--", linewidth=0.9)
        ax.text(np.log(config.PG["C"]) + 0.3, 3e3, f"log C:\n{100 * AN['q1_quantisation']['frac_truncated_at_C']:.1f}%\nabove",
                fontsize=5.8 * FS, color=TEXT2, va="top")
        ax.set_yscale("log")
        ax.set_xlabel("per-token log(π_old / μ), round 0")
        ax.set_ylabel("tokens")
        ax.legend(loc="upper left", frameon=False)
    panel(ax, "a", "Quantisation as off-policyness")
    ax = axs[1]
    q2 = AN.get("q2_staleness", {})
    keys = [k for k in ("stale_r0_under_r1", "fresh_r1_under_r1", "stale_r1_under_r2", "fresh_r2_under_r2") if k in q2]
    lab = {"stale_r0_under_r1": "r0 data\nunder π₁", "fresh_r1_under_r1": "r1 data\nunder π₁",
           "stale_r1_under_r2": "r1 data\nunder π₂", "fresh_r2_under_r2": "r2 data\nunder π₂"}
    x = np.arange(len(keys))
    seq = [q2[k]["ess_frac_sequence"] for k in keys]
    tok = [q2[k].get("per_token_ess_frac", np.nan) for k in keys]
    ax.bar(x - 0.2, seq, 0.38, color=S[3], label="sequence-level W")
    ax.bar(x + 0.2, tok, 0.38, color=S[2], label="per-token, truncated (B2)")
    for i, (a, b) in enumerate(zip(seq, tok)):
        ax.text(i - 0.2, a * 1.25, f"{a:.3f}" if a >= 0.001 else f"{a:.4f}", ha="center", fontsize=5.6 * FS, color=TEXT)
        if b == b:
            ax.text(i + 0.2, b * 1.25, f"{b:.2f}", ha="center", fontsize=5.6 * FS, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 40)
    ax.set_xticks(x, [lab[k] for k in keys])
    ax.set_ylabel("ESS / N")
    ax.legend(loc="upper center", frameon=False, fontsize=5.6 * FS, ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax.grid(axis="x", visible=False)
    panel(ax, "b", "Effective sample size")
    ax = axs[2]
    for i, (k, name) in enumerate((("bonus_async", "run 1: 16 steps/version"), ("bonus_async2", "run 2: steps from new data"))):
        b = AN.get(k)
        if not b:
            continue
        L = sorted(int(x) for x in b["by_lag"])
        ax.plot(L, [b["by_lag"][str(l)]["per_token_mean_w"] for l in L], marker="o", ms=3, color=S[4 + i], label=f"mean w, {name}")
        ax.plot(L, [b["by_lag"][str(l)]["ess_frac_sequence"] for l in L], marker="s", ms=3, color=S[4 + i], linestyle=":",
                label=f"seq. ESS/N, {name}")
    ax.set_xlabel("policy lag (versions)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center left", frameon=False, fontsize=5.4 * FS, bbox_to_anchor=(0.0, 0.5))
    panel(ax, "c", "Asynchronous loop (bonus)")
    save(fig, "fig2_offpolicy.pdf")


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig_training():
    runs = config.RUNS_DIR
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 3.0 * HS))
    style = {"r1": "-", "r2": "--", "r3": ":"}
    for r in ("r1", "r2", "r3"):
        log = rf.load_log(runs / f"{r}_dpo")
        if not log:
            continue
        st = [x["step"] for x in log]
        for ax, k in zip(axs[0], ("loss", "margin", "accuracy")):
            ax.plot(st, rf.smooth([x[k] for x in log]), color=S[0], linestyle=style[r], label=f"DPO round {r[1]}")
    for ax, (k, t) in zip(axs[0], (("loss", "DPO loss"), ("margin", "implicit reward margin"), ("accuracy", "preference accuracy"))):
        panel(ax, "abc"[list(axs[0]).index(ax)], t)
    axs[0][0].axhline(np.log(2), color=NEUTRAL, linewidth=0.8, linestyle="--")
    axs[0][0].legend(frameon=False)
    series = [("r1_pg", S[1], "-", "B2 round 1"), ("r1_naive", S[2], "-", "naive B2 round 1"),
              ("r2_pg", S[1], "--", "B2 round 2"), ("r3_pg", S[1], ":", "B2 round 3")]
    for run, c, ls, lab in series:
        log = rf.load_log(runs / run)
        if not log:
            continue
        st = [x["step"] for x in log]
        for ax, k in zip(axs[1], ("clip_frac", "mean_w", "kl")):
            ax.plot(st, rf.smooth([x[k] for x in log]), color=c, linestyle=ls, label=lab)
    for i, (k, t) in enumerate((("clip_frac", "B2 clip fraction"), ("mean_w", "mean w_t = min(π_old/μ, C)"), ("kl", "KL to π_ref (k3)"))):
        panel(axs[1][i], "def"[i], t)
        axs[1][i].set_xlabel("optimiser step")
    axs[1][0].legend(frameon=False, loc="upper right", fontsize=5.8 * FS)
    save(fig, "fig3_training.pdf")


# ------------------------------------------------------------------------------------------------ Fig. 4
def _evals():
    d = config.RESULTS_DIR / "eval"
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*.json") if p.stem != "table"}


def fig_results():
    res = _evals()
    hb = AN["heldout"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.95 * HS), gridspec_kw={"width_ratios": [0.8, 1.15, 1.25]})
    ax = axs[0]
    rounds = AN["rounds"]
    keys = sorted(rounds)
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [rounds[k]["mean_train_reward"] for k in keys], 0.38, color=S[1], label="mean train reward")
    ax.bar(x + 0.2, [rounds[k]["zero_variance_fraction"] for k in keys], 0.38, color=NEUTRAL, label="zero-variance groups")
    for i, k in enumerate(keys):
        ax.text(i - 0.2, rounds[k]["mean_train_reward"] + 0.01, f"{rounds[k]['mean_train_reward']:.2f}", ha="center", fontsize=5.3 * FS)
        ax.text(i + 0.2, rounds[k]["zero_variance_fraction"] + 0.01, f"{rounds[k]['zero_variance_fraction']:.2f}", ha="center", fontsize=5.3 * FS)
    ax.set_xticks(x, [f"{k[1]}\n{'base' if k == 'r0' else 'B2-r' + k[1]}" for k in keys])
    ax.set_xlabel("round (sampled by)")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.legend(frameon=False, loc="upper right", fontsize=5.6 * FS)
    ax.grid(axis="x", visible=False)
    panel(ax, "a", "Rollouts per round")
    ax = axs[1]
    for meth, c in (("dpo", S[0]), ("pg", S[1])):
        names = ["base"] + [f"{meth}-r{i}" for i in (1, 2, 3)]
        xs = [i for i, n in enumerate(names) if n in hb]
        ys = [hb[names[i]]["pass@1"] for i in xs]
        lo = [hb[names[i]]["pass@1"] - hb[names[i]]["pass@1_ci95"][0] for i in xs]
        hi = [hb[names[i]]["pass@1_ci95"][1] - hb[names[i]]["pass@1"] for i in xs]
        ax.errorbar(np.array(xs) + (0.04 if meth == "pg" else -0.04), ys, yerr=[lo, hi], marker="o", ms=3, color=c, capsize=1.5,
                    elinewidth=0.7, label="DPO" if meth == "dpo" else "B2")
    pts = [("naive-r1", S[2], "D", "naive B2"), ("kto-signal-r1", S[3], "^", "KTO (B2's data)"),
           ("kto-pairs-r1", S[3], "v", "KTO (DPO's data)"), ("sft-r1", S[5], "s", "SFT (Bhaskera)")]
    for n, c, mk, lab in pts:
        if n in hb:
            ax.plot([1 + 0.12], [hb[n]["pass@1"]], marker=mk, ms=4, color=c, linestyle="none", label=lab)
    if "async2-v12" in hb:
        ax.plot([1.3], [hb["async2-v12"]["pass@1"]], marker="*", ms=6, color=S[4], linestyle="none", label="async run 2")
    ax.set_xticks(range(4), ["base", "1", "2", "3"])
    ax.set_xlabel("round")
    ax.set_ylabel("held-out pass@1")
    ax.legend(frameon=False, loc="upper left", fontsize=5.3 * FS, ncol=2, columnspacing=0.6, handletextpad=0.3)
    ax.set_ylim(0, 0.82)
    panel(ax, "b", "Held-out pass@1 (95% CI over tasks)")
    ax = axs[2]
    ab = AN.get("ablations", {})
    lab = {"q2_stale_data_round2": "Q2 + stale data, r2", "q4_lora_targets": "Q4 all 7 vs q,k,v,o",
           "q5_std_norm": "Q5 std-norm", "naive_vs_b2_round1": "B2 \u2212 naive, r1",
           "naive_vs_b2_seeds": "B2 \u2212 naive, 3 seeds", "env_change_round1": "new env., r1",
           "env_change_round2": "new env., r2", "sft_vs_b2_round1": "B2 \u2212 SFT, r1",
           "sft_vs_dpo_round1": "DPO \u2212 SFT, r1"}
    keys = [k for k in lab if k in ab]
    if "naive_vs_b2_seeds" in keys:                  # the 3-seed comparison replaces the single run
        keys.remove("naive_vs_b2_round1")
    for i, k in enumerate(keys):
        o = ab[k]["pooled"] if k == "naive_vs_b2_seeds" else ab[k]
        ax.errorbar([o["b_minus_a"]], [i], xerr=[[o["b_minus_a"] - o["ci95"][0]], [o["ci95"][1] - o["b_minus_a"]]], fmt="o",
                    ms=3, color=S[1], ecolor=TEXT2, capsize=1.5, elinewidth=0.8)
        ax.annotate(f"{o['b_minus_a']:+.3f}", (o["ci95"][1], i), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=5.8 * FS, color=TEXT)
    ax.axvline(0, color=NEUTRAL, linewidth=0.8)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.04))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0"))
    ax.set_yticks(range(len(keys)), [lab[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("Δ held-out pass@1 (paired, 95% CI)")
    ax.grid(axis="y", visible=False)
    panel(ax, "c", "Ablations")
    save(fig, "fig4_results.pdf")


# ------------------------------------------------------------------------------------------------ table
def table_heldout():
    hb = dict(AN["heldout"], **AN.get("heldout_rerun", {}))
    rows = [("base", "base model"), ("dpo-r1", "DPO, round 1"), ("pg-r1", "B2, round 1"), ("naive-r1", "naive B2, round 1"),
            ("dpo-r2", "DPO, round 2"), ("pg-r2", "B2, round 2"), None,
            ("dpo-r3", "DPO, round 3"), ("pg-r3", "B2, round 3"), ("kto-r1", "KTO, all labels"),
            ("kto-signal-r1", "KTO, B2's data"), ("kto-pairs-r1", "KTO, DPO's data"), ("sft-r1", "SFT (Bhaskera), round 0 data"),
            ("pgnostd-r1", "B2 without std-norm"), None,
            ("pg-r1-env2", "B2 round 1, new env.$^*$"), ("pg-r1-attn", "B2, LoRA on q,k,v,o$^*$"),
            ("pg-r2-env2", "B2 round 2, new env.$^*$"), ("pg-r2-nostale", "B2 round 2, no stale data$^*$"), None,
            ("async-v12", "async run 1 (16 steps/version)"), ("async2-v12", "async run 2 (steps from data)")]
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"model & pass@1 [95\% CI] & pass@8 & tier 1 / 2 & format & cut \\", r"\midrule"]
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        n, lab = r
        if n not in hb:
            continue
        h = hb[n]
        t = h["by_tier"]
        lines.append(f"{lab} & {h['pass@1']:.3f} [{h['pass@1_ci95'][0]:.2f}, {h['pass@1_ci95'][1]:.2f}] & {h['pass@8']:.3f} & "
                     f"{t['1']['pass@1']:.2f} / {t['2']['pass@1']:.2f} & {h['format_ok']:.2f} & {h['length_capped']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TABD.mkdir(parents=True, exist_ok=True)
    (TABD / "heldout.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TABD / "heldout.tex")


def fig_rounds_only():
    """Slides: held-out pass@1 by round alone (bonus slide)."""
    hb = AN["heldout"]
    fig, ax = plt.subplots(figsize=(COL, 2.2 * HS))
    for meth, c, lab in (("dpo", S[0], "DPO on the B2 policy"), ("pg", S[1], "B2")):
        names = ["base"] + [f"{meth}-r{i}" for i in (1, 2, 3)]
        xs = [i for i, n in enumerate(names) if n in hb]
        ys = [hb[names[i]]["pass@1"] for i in xs]
        lo = [hb[names[i]]["pass@1"] - hb[names[i]]["pass@1_ci95"][0] for i in xs]
        hi = [hb[names[i]]["pass@1_ci95"][1] - hb[names[i]]["pass@1"] for i in xs]
        ax.errorbar(np.array(xs) + (0.04 if meth == "pg" else -0.04), ys, yerr=[lo, hi], marker="o", ms=4, color=c,
                    capsize=2, elinewidth=0.8, label=lab)
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8 * FS, color=c)
    ax.set_xticks(range(4), ["base", "round 1", "round 2", "round 3"])
    ax.set_ylabel("held-out pass@1")
    ax.set_ylim(0, 0.55)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_rounds.pdf")


def main():
    fig_sampler()
    fig_offpolicy()
    fig_training()
    fig_results()
    if SLIDES:
        fig_rounds_only()
    else:
        table_heldout()


if __name__ == "__main__":
    main()
