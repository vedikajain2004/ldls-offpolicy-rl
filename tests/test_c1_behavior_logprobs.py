#!/usr/bin/env python3
"""Check C1: teacher-forced rescoring of 20 stored completions in llama.cpp (same model, same settings,
same grammar) matches the stored behavior_logprobs within 1e-3 per token.

Two layouts are reported:
  replay  teacher forcing with the same batch layout as sampling (the group stepped token by token): must
          reproduce the stored log-probs (pass criterion, tolerance 1e-3; in practice bit-identical).  This
          proves the bookkeeping: same model, temperature, grammar mask, token alignment and positions.
  batch   each completion rescored in ONE forward pass (prompt + completion together): an independent
          numerical path.  On the tiny model it also agrees (< 1e-3); on the real Llama-3.2-1B Q4_K_M,
          llama.cpp's CPU numerics depend on batch shape (mean |diff| ~0.02, max ~0.4 on Param Rudra), with any
          thread count, without weight repacking, without llamafile and with AVX2 only, so it is reported,
          not required.  The stored values are exact for what was sampled; see README, finding 9.

    python tests/test_c1_behavior_logprobs.py --rollouts data/r0/rollouts.jsonl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402

TOL = 1e-3


def rescore(rollouts: Path, layout: str, limit: int, model: str, out: Path) -> list:
    rows = read_jsonl(rollouts)
    s = rows[0]["sampler"]
    prompts = rollouts.parent / s["prompts_file"]
    cmd = [config.SAMPLER_BIN, "-m", model, "--prompts", prompts, "--rescore", rollouts, "--out", out,
           "--rescore-layout", layout, "--rescore-limit", limit, "-G", s["settings"]["G"],
           "--max-new", s["settings"]["max_new_tokens"], "-t", s["threads"], "--fa", s["flash_attn"]]
    if s.get("grammar"):
        cmd += ["--grammar", config.ROOT / s["grammar"], "--grammar-trigger", s["grammar_trigger"]]
    if s.get("kv_unified"):
        cmd += ["--kv-unified"]
    if s.get("no_repack"):
        cmd += ["--no-repack"]
    if s.get("kv_f32"):
        cmd += ["--kv-f32"]
    if s.get("no_mmap"):
        cmd += ["--no-mmap"]
    if s.get("lora_path"):
        cmd += ["--lora", s["lora_path"]]
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
    by_id = {r["task_id"]: r for r in rows}
    diffs = []
    for o in read_jsonl(out):
        r = by_id[o["task_id"]]
        for j, ci in enumerate(o["completion_index"]):
            a = r["behavior_logprobs"][ci]
            b = o["behavior_logprobs"][j]
            assert r["token_ids"][ci] == o["token_ids"][j], (o["task_id"], ci, "token ids differ")
            assert len(a) == len(b) == len(r["token_ids"][ci]), (o["task_id"], ci, "lengths differ", len(a), len(b))
            d = [abs(x - (y if y is not None else float("-inf"))) for x, y in zip(a, b)]
            diffs.append({"task_id": o["task_id"], "completion": ci, "tokens": len(d), "max_abs": max(d),
                          "mean_abs": sum(d) / len(d)})
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model", default=str(config.GGUF_Q4))
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    rp = Path(args.rollouts)
    res = {}
    for layout in ("batch", "replay"):
        # replay steps whole groups (G completions of a task together, as when sampling), so --limit 20 replays
        # three groups of 8: 24 completions; batch rescoring stops at exactly --limit completions
        d = rescore(rp, layout, args.limit, args.model, rp.with_suffix(f".rescore_{layout}.jsonl"))
        assert len(d) >= args.limit, f"{layout}: only {len(d)} completions rescored, {args.limit} required"
        toks = sum(x["tokens"] for x in d)
        worst = max(x["max_abs"] for x in d)
        res[layout] = {"completions": len(d), "tokens": toks, "max_abs_diff": worst,
                       "mean_abs_diff": sum(x["mean_abs"] * x["tokens"] for x in d) / toks,
                       "tokens_over_tol": sum(1 for x in d if x["max_abs"] > TOL), "per_completion": d}
    ok = res["replay"]["max_abs_diff"] <= TOL and res["replay"]["completions"] >= args.limit
    res["required_completions"] = args.limit
    res["model"] = args.model
    res["tolerance"] = TOL
    res["pass"] = ok
    res["pass_criterion"] = f"replay layout: at least {args.limit} completions, every token within tolerance"
    res["batch_layout_within_tolerance"] = res["batch"]["max_abs_diff"] <= TOL
    out = config.RESULTS_DIR / "checks" / f"c1_behavior_logprobs_{rp.parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for layout in ("batch", "replay"):
        r = res[layout]
        print(f"{layout:6s}: {r['completions']} completions, {r['tokens']} tokens, max |diff| {r['max_abs_diff']:.2e}, "
              f"mean |diff| {r['mean_abs_diff']:.2e}")
    print("C1", "PASS" if ok else "FAIL", f"(replay layout, tolerance {TOL}); single-pass layout "
          + ("also within tolerance" if res["batch_layout_within_tolerance"] else "differs: batch-shape numerics, reported"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
