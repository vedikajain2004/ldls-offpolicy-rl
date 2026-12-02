#!/usr/bin/env python3
"""Download Llama-3.2-1B-Instruct into models/hf/ and record the exact revision.

    python scripts/get_model.py --repo unsloth/Llama-3.2-1B-Instruct   # ungated mirror, same weights (Rudra:
                                                                       # no HF token on the shared account)
    python scripts/get_model.py                                        # meta-llama (gated: needs `hf auth login`)
    python scripts/get_model.py --revision <sha>                       # pin the exact commit

On Param Rudra both the GGUF (mu) and the trainer (pi) are made from this one folder, so they are the same
checkpoint by construction; models/hf/<name>/REVISION and SOURCE record which one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=config.HF_MODEL_ID)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", default=str(config.HF_DIR))
    args = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(args.repo, revision=args.revision)
    sha = info.sha
    snapshot_download(args.repo, revision=sha, local_dir=args.out,
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*", "LICENSE*", "*.txt"])
    Path(args.out, "REVISION").write_text(sha + "\n")
    Path(args.out, "SOURCE").write_text(args.repo + "\n")
    print(f"downloaded {args.repo}@{sha} -> {args.out}")


if __name__ == "__main__":
    main()
