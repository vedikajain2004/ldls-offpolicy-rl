#!/usr/bin/env python3
"""sha256 and size of every large file the runs made or used, for the repository (results/manifest.json).

The brief asks for rollout and result files, or their hashes if large. Rollouts of the training rounds go
to GitHub themselves (rudra/pack_results.sh --with-rollouts); the models, GGUFs, adapters, asynchronous
chunks, benchmark and evaluation completions stay on Rudra and are listed here, so a copy can be checked
against what produced the results. Run it as a CPU job before cleaning up:

    python slurm/submit.py --cpu manifest -- python scripts/manifest.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

PATTERNS = [
    "models/hf/*/model.safetensors", "models/hf/*/model-*.safetensors", "models/hf/*/*.json", "models/gguf*/*.gguf",
    "data/r[0-9]/rollouts.jsonl", "data/r[0-9]/pairs_tok.jsonl", "data/r0-twoshot/rollouts.jsonl",
    "data/3b/r0/rollouts.jsonl", "data/3b/r0/pairs_tok.jsonl", "data/bench/*.jsonl", "data/eval/*.jsonl",
    "data/async*/rollouts/*.jsonl", "data/async*/policies/v*/adapter/adapter_model.safetensors",
    "data/async*/policies/v*/adapter.gguf",
    "runs/*/adapter/adapter_model.safetensors", "runs/*/adapter.gguf",
    "runs/3b/*/adapter/adapter_model.safetensors", "runs/3b/*/adapter.gguf",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    root = config.ROOT
    files = sorted({p for pat in PATTERNS for p in root.glob(pat) if p.is_file()})
    t0 = time.time()
    out = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(root), "files": {}}
    for p in files:
        out["files"][str(p.relative_to(root))] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    out["total_bytes"] = sum(v["bytes"] for v in out["files"].values())
    dst = root / "results" / "manifest.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"{len(files)} files, {out['total_bytes'] / 1e9:.2f} GB hashed in {time.time() - t0:.0f} s -> {dst}")


if __name__ == "__main__":
    main()
