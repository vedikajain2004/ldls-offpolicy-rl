#!/usr/bin/env python3
"""Download Llama-3.2-1B-Instruct (or 3B) into models/hf/ and record the exact revision.

    python scripts/get_model.py --repo unsloth/Llama-3.2-1B-Instruct   # ungated mirror, same weights (Rudra:
                                                                       # no HF token on the shared account)
    python scripts/get_model.py                                        # meta-llama (gated: needs `hf auth login`)
    python scripts/get_model.py --revision <sha>                       # pin the exact commit

On Param Rudra both the GGUF (mu) and the trainer (pi) are made from this one folder, so they are the same
checkpoint by construction; models/hf/<name>/REVISION and SOURCE record which one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=config.HF_MODEL_ID)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", default=str(config.HF_DIR))
    ap.add_argument("--no-weights", action="store_true", help="configs and tokenizer only (no *.safetensors)")
    ap.add_argument("--hashes-out", default=None,
                    help="also write the repo's file listing at this revision (size, LFS sha256 or git blob id)")
    ap.add_argument("--hashes-only", action="store_true", help="write --hashes-out and download nothing")
    args = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=bool(args.hashes_out))
    sha = info.sha
    if args.hashes_out:
        files = {}
        for f in info.siblings or []:
            lfs = getattr(f, "lfs", None)
            files[f.rfilename] = ({"size": getattr(lfs, "size", None) or f.size, "sha256": lfs.sha256} if lfs is not None
                                  else {"size": f.size, "blob_id": f.blob_id})
        Path(args.hashes_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.hashes_out).write_text(json.dumps({"repo": args.repo, "revision": sha, "files": files}, indent=1) + "\n")
        print(f"listing of {args.repo}@{sha}: {len(files)} files -> {args.hashes_out}")
    if args.hashes_only:
        return
    pats = ["*.json", "tokenizer*", "LICENSE*", "*.txt"] + ([] if args.no_weights else ["*.safetensors"])
    snapshot_download(args.repo, revision=sha, local_dir=args.out, allow_patterns=pats)
    Path(args.out, "REVISION").write_text(sha + "\n")
    Path(args.out, "SOURCE").write_text(args.repo + "\n")
    print(f"downloaded {args.repo}@{sha} -> {args.out}" + (" (no weights)" if args.no_weights else ""))


if __name__ == "__main__":
    main()
