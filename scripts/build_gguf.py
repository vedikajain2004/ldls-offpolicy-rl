#!/usr/bin/env python3
"""Build the GGUF yourself (project rule): the same HF checkpoint we train -> BF16 GGUF -> Q4_K_M.

    python scripts/build_gguf.py                       # uses config.HF_DIR -> config.GGUF_DIR
    RL_TINY=1 python scripts/build_gguf.py             # the tiny smoke-test model

Writes <GGUF_DIR>/BUILD_INFO-<model>.json with the HF revision, the llama.cpp commit and file hashes, so the
gap between mu and pi has no unmeasured source (a third-party GGUF could come from another revision).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=str(config.HF_DIR))
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--keep-bf16", action="store_true",
                    help="keep the intermediate BF16 GGUF (default: delete it after quantizing; minimal data)")
    args = ap.parse_args()
    config.GGUF_DIR.mkdir(parents=True, exist_ok=True)
    hf = Path(args.hf)

    subprocess.check_call([sys.executable, config.LLAMA_CPP_DIR / "convert_hf_to_gguf.py", hf,
                           "--outtype", "bf16", "--outfile", config.GGUF_BF16])
    q = config.GGUF_DIR / f"{config.MODEL_TAG}-{args.quant}.gguf"
    subprocess.check_call([config.BIN_DIR / "llama-quantize", config.GGUF_BF16, q, args.quant])

    info = {
        "hf_dir": str(hf), "hf_revision": envutil.hf_revision(hf), "llama_cpp_commit": envutil.llama_cpp_commit(),
        "hf_files_sha256": {p.name: envutil.sha256_file(p) for p in sorted(hf.glob("*.safetensors"))},
        "gguf_bf16": config.GGUF_BF16.name, "gguf_bf16_sha256": envutil.sha256_file(config.GGUF_BF16),
        "gguf_quant": q.name, "gguf_quant_sha256": envutil.sha256_file(q),
        "gguf_quant_bytes": q.stat().st_size,
    }
    (config.GGUF_DIR / f"BUILD_INFO-{config.MODEL_TAG}.json").write_text(json.dumps(info, indent=2))   # one per model
    if not args.keep_bf16:
        config.GGUF_BF16.unlink()          # its sha256 is in BUILD_INFO-<model>.json; nothing reads it after quantizing
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
