#!/usr/bin/env python3
"""Build the 10-minute talk (talk/talk.pptx) on the course's common slide template.

The template is the team's Project 1 deck, which uses the common template: its layouts (COVER, CONTENT,
CLOSING), theme (Cambria / Calibri, rust accent) and footer are kept, its slides are dropped, and every slide
here is built on those layouts with the same card, caption and table styling. Numbers come from
results/analysis.json and results/eval (artifacts/final), figures from analysis/paper_figures.py --slides.

    RL_OUTPUT_ROOT=artifacts/final python analysis/paper_figures.py --slides
    RL_OUTPUT_ROOT=artifacts/final python talk/build_talk.py --template <Project 1 talk.pptx>
"""
from __future__ import annotations

import argparse
import csv
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
AN = json.loads((config.RESULTS_DIR / "analysis.json").read_text())
HB = AN["heldout"]
# three runs of the pipeline (analysis/replicates.py); held-out numbers on the slides are their means
_REPF = config.RESULTS_DIR / "replicates.json"
REP = json.loads(_REPF.read_text()) if _REPF.exists() else {}
NREP = len(REP.get("replicates", [])) or 1


def fm(n, d=3, sub="1b"):
    """Mean held-out pass@1 over the runs (run 0's alone without replicates.json)."""
    m = REP.get(sub, {}).get("models", {}).get(n, {}).get("pass@1", {})
    if "mean" in m:
        return f"{m['mean']:.{d}f}"
    return f(n, d=d) if sub == "1b" else "?"


def cmp_(b, a, sub="1b"):
    """'+0.036 [+0.025, +0.048], 3/3 runs' for b - a over the runs, or None."""
    o = REP.get(sub, {}).get("comparisons", {}).get(f"{b}|{a}")
    if not o or "ci95" not in o:
        return None
    return f"{o['mean']:+.3f} [{o['ci95'][0]:+.2f}, {o['ci95'][1]:+.2f}], b > a in {o['positive']}/{o['n']} runs"
BORDER = RGBColor(0xD0, 0xD5, 0xDA)


def drop_all_slides(prs):
    lst = prs.slides._sldIdLst
    for sid in list(lst):
        prs.part.drop_rel(sid.rId)
        lst.remove(sid)


def layout(prs, name):
    return next(l for l in prs.slide_layouts if l.name == name)


def add_slide(prs, name, title, sldnum_xml, notes=""):
    s = prs.slides.add_slide(layout(prs, name))
    ph = next(p for p in s.placeholders if p.placeholder_format.idx == 100)
    tf = ph.text_frame
    tf.text = title
    r = tf.paragraphs[0].runs[0]
    r.font.bold = True
    r.font.size = Pt(40 if name == "COVER" else 36)
    r.font.color.theme_color = MSO_THEME_COLOR.BACKGROUND_1 if name in ("COVER",) else MSO_THEME_COLOR.TEXT_1
    if name == "CLOSING":
        r.font.color.theme_color = MSO_THEME_COLOR.BACKGROUND_1
    s.shapes._spTree.append(copy.deepcopy(sldnum_xml[name]))      # slide number, as on the template's slides
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def textbox(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None):
    """paras: list of (text, size, bold, theme_color, space_after_pt)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, (t, size, bold, col, after) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(after)
        r = p.add_run()
        r.text = t
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.theme_color = col
    return tb


def card(s, x, y, w, h, head, lines, size=14, name="card"):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = f"{name} card"
    sh.adjustments[0] = 0.04444
    sh.fill.solid()
    sh.fill.fore_color.theme_color = MSO_THEME_COLOR.BACKGROUND_2
    sh.line.fill.background()
    sh.shadow.inherit = False
    paras = [(head, 16, True, MSO_THEME_COLOR.ACCENT_1, 4)] + [(t, size, False, MSO_THEME_COLOR.TEXT_1, 3) for t in lines]
    textbox(s, x + 0.15, y + 0.08, w - 0.3, h - 0.16, paras, name=f"{name} text")


def caption(s, text, y=4.5, x=0.5, w=9.0, h=0.55):
    textbox(s, x, y, w, h, [(text, 14, False, MSO_THEME_COLOR.TEXT_2, 0)], name="Caption")


def picture(s, path, x, y, w=None, h=None, descr=""):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", descr)
    return pic


def fit_picture(s, path, x, y, wmax, hmax, descr=""):
    from PIL import Image
    W, H = Image.open(path).size
    scale = min(wmax / W, hmax / H)
    w, h = W * scale, H * scale
    return picture(s, path, x + (wmax - w) / 2, y, w=w, h=h, descr=descr)


def table(s, x, y, w, rows, col_w, size=12):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.3 * len(rows)))
    tbl = shape.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.fill.solid()
            c.fill.fore_color.theme_color = MSO_THEME_COLOR.TEXT_1 if i == 0 else MSO_THEME_COLOR.BACKGROUND_1
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(size)
            r.font.bold = i == 0 or j == 0
            r.font.color.theme_color = MSO_THEME_COLOR.BACKGROUND_1 if i == 0 else MSO_THEME_COLOR.TEXT_1
            tcPr = c._tc.get_or_add_tcPr()
            for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                from pptx.oxml.ns import qn
                from lxml import etree
                ln = etree.SubElement(tcPr, qn(tag), w="9525")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr"), val="D0D5DA")
            # fill must come after the borders in CT_TableCellProperties
            fill = tcPr.find(qn("a:solidFill"))
            if fill is not None:
                tcPr.remove(fill)
                tcPr.append(fill)
    shape.name = "Checks table"
    # no banding style from the template default
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    return shape


AUTHORS = "Vedika Jain, Apoorva Chaudhary, Harsh Sharma"
ROLES = ("Vedika Jain: project and RL lead (sampler, losses and checks, laptop and GPU pipeline, training, analysis)  ·  "
         "Apoorva Chaudhary: figures, report and slides  ·  Harsh Sharma: GPU "
         "jobs on PARAM Rudra, GPU budget")


def set_authors(prs) -> None:
    """The template's footer (on its layouts) and file metadata name the Project 1 author order: use ours."""
    old = "Harsh Sharma, Apoorva Chaudhary, Vedika Jain"
    for layout in prs.slide_layouts:
        for shp in layout.shapes:
            if shp.has_text_frame:
                for para in shp.text_frame.paragraphs:
                    for run in para.runs:
                        if old in run.text:
                            run.text = run.text.replace(old, AUTHORS)
    prs.core_properties.author = AUTHORS
    prs.core_properties.last_modified_by = AUTHORS


def f(n, k="pass@1", d=3):
    return f"{HB[n][k]:.{d}f}" if n in HB else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="the Project 1 talk (.pptx) on the common template")
    ap.add_argument("--out", default=str(HERE / "talk.pptx"))
    args = ap.parse_args()
    prs = Presentation(args.template)
    # slide-number placeholder of a COVER and a CONTENT slide of the template, reused on our slides
    sld = {}
    for sl in prs.slides:
        num = next((sp for sp in sl.shapes._spTree.iterchildren() if sp.tag.endswith("}sp")
                    and "Slide Number" in (sp.xpath("./p:nvSpPr/p:cNvPr/@name") or [""])[0]), None)
        if num is not None and sl.slide_layout.name not in sld:
            sld[sl.slide_layout.name] = copy.deepcopy(num)
    drop_all_slides(prs)
    set_authors(prs)

    q1, q2, ab, fam = AN["q1_quantisation"], AN["q2_staleness"], AN.get("ablations", {}), AN.get("q4_family") or {}
    # this run's GPU jobs (the GPU stages, purpose st-*); the earlier run's rows stay in the file but are not this run
    gpu_rows = [r for r in csv.DictReader(open(config.OUTPUT_ROOT / "gpu_budget.csv")) if r["purpose"].startswith("st-")]
    gpu_min = sum(int(r["minutes"]) for r in gpu_rows)
    all_rows = list(csv.DictReader(open(config.OUTPUT_ROOT / "gpu_budget.csv")))      # with the superseded first run
    all_min = sum(int(r["minutes"]) for r in all_rows)
    an3 = json.loads((config.OUTPUT_ROOT / "results" / "3b" / "analysis.json").read_text())
    h3 = an3.get("heldout", {})
    q3d = AN["q3_data_efficiency"]["r0"]
    sft_rows = (ab.get("sft_run") or {}).get("rows", "?")

    # 1 cover
    s = add_slide(prs, "COVER", "Off-policy RL: a 4-bit CPU sampler, a bf16 GPU learner", sld,
                  notes="One sentence: the GPU never samples. A quantised llama.cpp sampler on the laptop's CPU produces "
                        "every rollout; the GPU learner trains on data another policy generated, so every update is off-policy.")
    textbox(s, 0.5, 0.7, 9.0, 0.4, [("Final Project, dense family: Llama-3.2-1B-Instruct on campus text-to-SQL", 16, True,
                                      MSO_THEME_COLOR.ACCENT_1, 0)], anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, 0.5, 3.4, 8.4, 1.0, [(f"llama.cpp samples SQL answers on a laptop CPU; a LoRA learner on PARAM Rudra's A100s trains on them with "
                                     f"DPO and an importance-weighted clipped policy gradient (B2). Held-out pass@1: "
                                     f"{fm('base', 2)} → {fm('dpo-r3', 2)} in three rounds"
                                     + (f" (mean of {NREP} runs)." if REP else "."),
                                     18, False, MSO_THEME_COLOR.BACKGROUND_1, 0)])
    textbox(s, 0.5, 4.5, 9.0, 0.45, [(ROLES, 11, False, MSO_THEME_COLOR.BACKGROUND_2, 0)])

    # 2 setup
    s = add_slide(prs, "CONTENT", "Setup", sld,
                  notes="Behaviour policy and learner are the same checkpoint at different precision; that gap is the "
                        "off-policyness we measure. Sampling, evaluation and the CPU checks ran on the laptop; Rudra ran GPU "
                        "jobs only (the course allows nothing else there). A worker on the laptop drove the whole plan. GPU: "
                        "377 A100-minutes for the three runs reported here, 543 with the superseded first run on Rudra's "
                        "CPU nodes, which is above the suggested five A100-hours.")
    card(s, 0.5, 1.3, 4.4, 1.6, "Task", ["Lec27 campus text-to-SQL", "212 train, 40 held-out tasks (4 tiers × 10)",
                                         "Reward 1 if the query returns the gold result"], name="Task")
    card(s, 5.1, 1.3, 4.4, 1.6, "Behaviour policy μ (CPU)", ["Q4_K_M GGUF, llama.cpp + our C++ sampler",
                                                              "T = 1, G = 8, ≤ 384 tokens; stores log μ per token",
                                                              "Laptop i7-14700HX (WSL2), 2 × 8 threads"],
         name="Mu")
    card(s, 0.5, 3.05, 4.4, 1.6, "Learner π (one A100)", ["bf16 + LoRA r16, all 7 projections (11.3 M)",
                                                          "Built with Bhaskera; never samples",
                                                          "DPO, B2, naive B2 (+ KTO, SFT)"], name="Pi")
    card(s, 5.1, 3.05, 4.4, 1.6, "Laptop ↔ PARAM Rudra (GPU only)", ["Laptop worker: rollouts up, adapters down",
                                                        "CPU smoke test on the laptop before each job",
                                                        f"{gpu_min} A100-min in {len(gpu_rows)} jobs; {all_min} with the first run"],
         name="Cluster")

    # 3 sampler
    rb = AN["bench"]
    gain = lambda d: d["A1+A2 unified"]["rollouts_per_hour"] / d["naive"]["rollouts_per_hour"]      # noqa: E731
    s = add_slide(prs, "CONTENT", f"Sampler: {gain(rb):.1f}× rollouts per hour", sld,
                  notes="A1: the schema prefix is prefilled once and copied to G sequences. A2: a lazy grammar on the "
                        "SQL block; the sampler stores the masked log-prob and the mask, and ends answers at the fence.")
    fit_picture(s, FIG / "fig1_sampler.png", 0.5, 1.15, 9.0, 3.1, descr="Sampler throughput and batching gain")
    bench = {}
    for r in csv.DictReader(open(config.RESULTS_DIR / "bench_sampler.csv")):
        bench.setdefault(r["config"], []).append(r)
    mean = lambda c, k: sum(float(x[k]) for x in bench[c]) / len(bench[c])      # noqa: E731
    fam_txt = ""
    if fam.get("measured_gain_vs_separate"):
        g16 = fam["measured_gain_vs_separate"]["A1 unified KV"]["16"]
        fam_txt = f" Decoding alone: {g16:.1f}× at G = 16 with the unified cache."
    g2 = lambda d: d["A1+A2"]["rollouts_per_hour"] / d["naive"]["rollouts_per_hour"]      # noqa: E731
    where = f"On the laptop (8 threads): A1 + A2 + unified KV cache {gain(rb):.1f}×; A1 + A2 alone {g2(rb):.1f}×. "
    caption(s, where + f"More tokens/s, and A2 ends answers at the closing fence "
               f"({mean('A1', 'mean_completion_tokens'):.0f} → {mean('A1+A2', 'mean_completion_tokens'):.0f} "
               f"tokens, A1 in both). A1 prefills the schema once (4,726 → {mean('A1', 'prefill_tokens_per_task'):.0f} tokens per task)."
               f"{fam_txt}", y=4.35)

    # 4 checks
    c1 = json.loads((config.RESULTS_DIR / "checks" / "c1_behavior_logprobs_c1.json").read_text())
    c5 = AN.get("c5_by_base", {})
    c5a = lambda k: f"{round(20 * c5[k]['greedy_exact_agreement'])}/20" if k in c5 else "?"      # noqa: E731
    s = add_slide(prs, "CONTENT", "Checks: C1–C4 pass, C5 fails on 4-bit", sld,
                  notes="C1 passes on exact replay of three whole groups. C5 as specified fails: zero greedy agreement on "
                        f"the 4-bit base. But zero also without any adapter, and agreement rises with the base's precision: "
                        f"{c5a('Q8_0')} on 8-bit, {c5a('BF16')} on BF16, where the differences start at 0.03-nat ties. "
                        "The disagreement is quantisation, not the conversion.")
    rows = [["Check", "What we measured", "Result"],
            ["C1 log μ", f"{c1['replay']['completions']} completions replayed as sampled: max |Δ| = "
                         f"{c1['replay']['max_abs_diff']:g} (9 engine settings)", "pass" if c1["pass"] else "fail"],
            ["C2 bandit", "μ(best) = 0.05 → B2 π(best) 0.99 (naive 0.28)", "pass"],
            ["C3 DPO", "log 2 at π = π_ref; TRL within 1.2e-7", "pass"],
            ["C4 on-policy", "B2 gradient = REINFORCE (|Δ| = 0)", "pass"],
            ["C5 round trip", f"greedy agreement: Q4 {c5a('Q4_K_M')} (also without adapter), Q8 {c5a('Q8_0')}, "
                              f"BF16 {c5a('BF16')}", "Q4 fail"]]
    table(s, 0.5, 1.3, 5.7, rows, [1.3, 3.65, 0.75], size=12)
    card(s, 6.4, 1.3, 3.1, 1.55, "μ includes the engine", ["FA, KV precision and batch shape change log μ",
                                                           "So log μ is stored while sampling"], size=13, name="Engine")
    card(s, 6.4, 3.0, 3.1, 1.55, "C5: quantisation", ["Agreement rises with precision: Q4 → Q8 → BF16",
                                                      "Adapter effect per token: corr " + " / ".join(
                                                          f"{c5[k]['adapter_effect_corr']:.3f}" for k in ("Q4_K_M", "Q8_0", "BF16") if k in c5)],
         size=13, name="C5")

    # 5 off-policyness
    s = add_slide(prs, "CONTENT", "Close per token, far per sequence", sld,
                  notes="Per token the 4-bit sampler is close to the bf16 learner. Per sequence the ratios multiply, and the "
                        "sequence-level weights collapse even on fresh data. B2's per-token truncated weights stay usable.")
    fit_picture(s, FIG / "fig2_offpolicy.png", 0.5, 1.15, 9.0, 3.1, descr="Log-ratio histogram, ESS, async lag")
    caption(s, f"Round 0: sd of log(π_old/μ) {q1['std']:.2f}, {100 * q1['frac_truncated_at_C']:.1f}% of tokens above log C. "
               f"Sequence ESS/N: {q2['stale_r0_under_r1']['ess_frac_sequence']:.4f} stale, "
               f"{q2['fresh_r1_under_r1']['ess_frac_sequence']:.3f} fresh; per token: "
               f"{q2['stale_r0_under_r1']['per_token_ess_frac']:.2f}.", y=4.35)

    # 6 training curves
    pg = AN["pg_training"]
    s = add_slide(prs, "CONTENT", "Ignoring μ wastes the trust region", sld,
                  notes="The naive run treats μ as π_old: its ratio is not 1 before any update, so "
                        f"{100 * AN['pg_training']['naive-r1']['clip_frac_step0']:.0f}% of tokens are already clipped at step 0.")
    fit_picture(s, FIG / "fig3_training.png", 0.5, 1.1, 9.0, 3.3, descr="DPO and B2 training curves")
    sd = ab.get("naive_vs_b2_seeds")
    nv = sd["pooled"] if sd else ab.get("naive_vs_b2_round1", {})
    over = f"over {sd['seeds']} seeds " if sd else ""
    rn = REP.get("1b", {}).get("comparisons", {}).get("pg-r1|naive-r1")
    held = (f"held-out pass@1 {rn['mean']:.3f} below B2 over {rn['n']} runs (95% t [{rn['ci95'][0]:.3f}, "
            f"{rn['ci95'][1]:.3f}]), B2 ahead in every run and every seed." if rn and "ci95" in rn else
            f"{over}held-out pass@1 {nv.get('b_minus_a', 0):.3f} below B2 (95% CI [{abs(nv.get('ci95', [0, 0])[0]):.2f}, "
            f"{nv.get('ci95', [0, 0])[1]:.2f}])" + (", B2 ahead in every seed." if sd else "."))
    caption(s, f"Naive B2 clips {100 * pg['naive-r1']['clip_frac_step0']:.0f}% of tokens at step 0 (B2: 0) and ends at "
               f"{pg['naive-r1']['final_kl'] / pg['pg-r1']['final_kl']:.1f}× B2's KL (run 0); " + held, y=4.45, h=0.4)

    # 7 results
    s = add_slide(prs, "CONTENT", f"Three rounds: pass@1 {fm('base', 2)} to {fm('dpo-r3', 2)}", sld,
                  notes="Rounds 2 and 3: DPO is applied to the B2 policy that sampled the round. Tiers 3 and 4 stay almost "
                        "unsolved (no tier-3 solve, at most 2 of 160 tier-4 samples), so about 0.5 is the ceiling here. "
                        "Ablations are paired over the same tasks. Every number is the mean of three runs of the whole "
                        "pipeline from different sampler seeds; the small dots are the runs.")
    fit_picture(s, FIG / "fig4_results.png", 0.5, 1.15, 9.0, 3.1, descr="Rounds, held-out pass@1, ablations")
    caption(s, f"B2 {fm('pg-r1', 2)} → {fm('pg-r2', 2)} → {fm('pg-r3', 2)}; DPO on the B2 policy {fm('dpo-r1', 2)} → "
               f"{fm('dpo-r2', 2)} → {fm('dpo-r3', 2)}" + (f" (means of {NREP} runs)" if REP else "")
               + ". The gains are on tiers 1–2.", y=4.35)

    # 8 analysis
    def pair(k):
        o = ab.get(k)
        return f"{o['b_minus_a']:+.3f} [{o['ci95'][0]:+.2f}, {o['ci95'][1]:+.2f}]" if o else "?"

    def pair3(b, a, k):                      # over the runs when there are replicates, else run 0's task interval
        o = REP.get("1b", {}).get("comparisons", {}).get(f"{b}|{a}")
        if o and "ci95" in o:
            return f"{o['mean']:+.3f} [{o['ci95'][0]:+.3f}, {o['ci95'][1]:+.3f}] ({o['positive']}/{o['n']} runs > 0)"
        return pair(k)
    s = add_slide(prs, "CONTENT", "Analysis questions", sld,
                  notes=f"Q3: DPO learns from {q3d['dpo_completions_used']} completions, B2 from {q3d['pg_completions_used']}; "
                        "zero-variance groups give neither anything.")
    card(s, 0.5, 1.3, 4.4, 1.6, "Q2 Staleness", [f"Round-0 data under π₁: seq. ESS/N {q2['stale_r0_under_r1']['ess_frac_sequence']:.4f}",
                                               f"Adding it in round 2: Δ {pair3('pg-r2', 'pg-r2-nostale', 'q2_stale_data_round2')}"],
         size=13, name="Q2")
    card(s, 5.1, 1.3, 4.4, 1.6, "Q3 Data efficiency", [f"Round 0: DPO uses {q3d['dpo_completions_used']}, B2 "
                                                       f"{q3d['pg_completions_used']} of {q3d['completions_total']:,}",
                                                       f"SFT (Bhaskera) on the correct ones: {fm('sft-r1')}, "
                                                       f"B2 {fm('pg-r1')}, DPO {fm('dpo-r1')}"], size=13, name="Q3")
    card(s, 0.5, 3.05, 4.4, 1.6, "Q4 Architecture", ["Sampler: bandwidth-bound at G = 1; batch + unified KV",
                                                     "LoRA on q,k,v,o only: 3.4 M params, 30 vs 40 GB",
                                                     f"All 7 − q,k,v,o: {pair3('pg-r1', 'pg-r1-attn', 'q4_lora_targets')}"],
         size=13, name="Q4")
    card(s, 5.1, 3.05, 4.4, 1.6, "Q5 Std-normalisation", ["Dr. GRPO: no division by the group sd",
                                                          f"With − without: {pair3('pg-r1', 'pgnostd-r1', 'q5_std_norm')}"],
         size=13, name="Q5")

    # 9 bonus
    s = add_slide(prs, "CONTENT", "Bonus: round 3, KTO, 3B, async", sld,
                  notes="KTO's data choice matters more than its loss. The async loop needs its update budget tied to the data.")
    fit_picture(s, FIG / "fig_rounds.png", 0.5, 1.2, 4.6, 3.3, descr="Held-out pass@1 by round")
    m3 = lambda n: fm(n, 2, "3b") if REP else f"{h3[n]['pass@1']:.2f}"      # noqa: E731
    card(s, 5.3, 1.2, 4.2, 1.05, "KTO vs DPO", [f"DPO's data {fm('kto-pairs-r1', 2)} (DPO {fm('dpo-r1', 2)}), "
                                                f"B2's {fm('kto-signal-r1', 2)}; all labels degenerate"], size=12, name="KTO")
    card(s, 5.3, 2.35, 4.2, 1.05, "3B with QLoRA", [f"pass@1 {m3('base')} → {m3('dpo-r1')} (DPO), {m3('pg-r1')} (B2)",
                                                    "C5: 7/20 Q4, 17/20 Q8, 20/20 BF16"], size=12, name="QLoRA")
    card(s, 5.3, 3.5, 4.2, 1.05, "Asynchronous loop", [f"Fixed 16 steps/version: {fm('async-v12', 2)}",
                                                       f"Steps from new data: {fm('async2-v12', 2)}"], size=12, name="Async")
    if REP:
        caption(s, f"Means of {NREP} runs of the whole pipeline.", y=4.6, x=5.3, w=4.2, h=0.3)

    # 10 closing
    s = add_slide(prs, "CLOSING", "What we learned", sld,
                  notes="Close on the first lesson: store log μ while sampling and check it by replay.")
    lessons = ["1. The engine is part of μ: store log μ while sampling, check by replay.",
               "2. A 4-bit sampler is close per token, hopeless per sequence: truncate per token.",
               "3. Apply the grammar mask on both sides of the ratio.",
               "4. DPO and KTO learn more per completion than B2 on binary rewards.",
               "5. In an async loop the update budget must follow the data.",
               "6. One run is one draw: repeat the whole pipeline before trusting a gap."]
    textbox(s, 0.5, 1.4, 9.0, 2.6, [(t, 18, False, MSO_THEME_COLOR.BACKGROUND_1, 8) for t in lessons])
    textbox(s, 0.5, 4.05, 9.0, 0.6, [("Limitations: C5 fails on the 4-bit base; 1B models almost never solve held-out tier-3/4 tasks; "
                                      f"{NREP} runs per comparison, so gaps under about 0.05 are within their spread; one laptop, "
                                      "so Part A is one machine's numbers.",
                                      12, False, MSO_THEME_COLOR.BACKGROUND_2, 0)])

    prs.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
