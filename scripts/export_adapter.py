#!/usr/bin/env python3
"""Stage 4: bring a trained PEFT adapter back to llama.cpp.

    python scripts/export_adapter.py --adapter runs/r1_pg/adapter            # -> runs/r1_pg/adapter.gguf
    python scripts/export_adapter.py --adapter runs/r1_pg/adapter --merge    # fallback path

Path A (default): convert_lora_to_gguf.py, then load with --lora on the Q4_K_M base.  mu is then
"Q4_K_M base + f16 LoRA delta", pi is "bf16 base + LoRA": the gap stays a quantisation gap.
Path B (--merge): merge the adapter into the bf16 weights, convert_hf_to_gguf.py, quantise again to
Q4_K_M.  Use it only if path A fails for the architecture; the merged weights are re-quantised, so the
LoRA delta itself is quantised too.  The script records which path was used (export.json).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.envutil import sha256_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="smoke test: the converter and the base config exist")
    args = ap.parse_args()
    ad = Path(args.adapter)
    if args.dry_run:
        for f in (config.LLAMA_CPP_DIR / "convert_lora_to_gguf.py", Path(config.HF_DIR) / "config.json"):
            if not f.exists():
                sys.exit(f"missing {f}")
        print("export_adapter dry run ok")
        return
    if not args.merge:
        out = Path(args.out or ad.parent / "adapter.gguf")
        subprocess.check_call([sys.executable, config.LLAMA_CPP_DIR / "convert_lora_to_gguf.py", "--base", config.HF_DIR,
                               "--outtype", "f16", "--outfile", out, ad])
        info = {"path": "A: convert_lora_to_gguf + --lora on Q4_K_M base", "adapter_gguf": str(out),
                "sha256": sha256_file(out), "base_gguf": str(config.GGUF_Q4)}
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        merged_dir = ad.parent / "merged-hf"
        base = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, ad).merge_and_unload()
        model.save_pretrained(merged_dir, safe_serialization=True)
        AutoTokenizer.from_pretrained(config.HF_DIR).save_pretrained(merged_dir)
        bf16 = ad.parent / "merged-BF16.gguf"
        out = Path(args.out or ad.parent / "merged-Q4_K_M.gguf")
        subprocess.check_call([sys.executable, config.LLAMA_CPP_DIR / "convert_hf_to_gguf.py", merged_dir,
                               "--outtype", "bf16", "--outfile", bf16])
        subprocess.check_call([config.BIN_DIR / "llama-quantize", bf16, out, "Q4_K_M"])
        info = {"path": "B: merge + convert_hf_to_gguf + llama-quantize Q4_K_M", "model_gguf": str(out),
                "sha256": sha256_file(out)}
    (ad.parent / "export.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
