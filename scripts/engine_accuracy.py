#!/usr/bin/env python3
"""How close is each llama.cpp sampling path to the model itself?  Scores stored completions with the HF
checkpoint in fp32 on the CPU and compares token log-probs with the stored behaviour log-probs.

    python scripts/engine_accuracy.py data/bench/naive_L10_N384_rep0.jsonl data/bench/A1_L10_N384_rep0.jsonl

Only unmasked completions are compared (no grammar), so both sides are plain softmax log-probs.  The gap
mixes Q4_K_M quantisation (common to all paths) with each path's numerics; a path whose gap is much larger
than the others' computes a different distribution, not just a slightly noisy one.  Writes
results/checks/engine_accuracy.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.envutil import read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--completions", type=int, default=24, help="per file")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(int(config.THREADS))
    model = AutoModelForCausalLM.from_pretrained(str(config.HF_DIR), dtype=torch.float32).eval()
    res = {}
    for f in args.files:
        rows = read_jsonl(Path(f))
        d_all, bias, n = [], [], 0
        for r in rows:
            prompt = r["prompt_ids"]
            for ids, lps in zip(r["token_ids"], r["behavior_logprobs"]):
                if n >= args.completions:
                    break
                x = torch.tensor([prompt + ids])
                with torch.no_grad():
                    logp = torch.log_softmax(model(x).logits[0, len(prompt) - 1:-1].double(), -1)
                hf = logp.gather(1, torch.tensor(ids).unsqueeze(1)).squeeze(1).tolist()
                d = [a - b for a, b in zip(lps, hf)]
                d_all += [abs(v) for v in d]
                bias += d
                n += 1
        q = sorted(d_all)
        res[Path(f).stem] = {"completions": n, "tokens": len(d_all), "mean_abs": statistics.mean(d_all),
                             "p50_abs": q[len(q) // 2], "p95_abs": q[int(0.95 * len(q))], "max_abs": q[-1],
                             "mean_signed": statistics.mean(bias)}
        r_ = res[Path(f).stem]
        print(f"{Path(f).stem:28s} {n:3d} completions {len(d_all):5d} tokens  |log mu - log p_hf|: mean {r_['mean_abs']:.4f}"
              f"  p50 {r_['p50_abs']:.4f}  p95 {r_['p95_abs']:.4f}  max {r_['max_abs']:.3f}  signed {r_['mean_signed']:+.4f}",
              flush=True)
    out = config.RESULTS_DIR / "checks" / "engine_accuracy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
