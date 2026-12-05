#!/usr/bin/env python3
"""Is a GGUF built on the laptop byte-identical to the one built from the same Meta checkpoint before?

    python rudra/laptop/compare_gguf.py <gguf> [--ref other.gguf] [--build-info BUILD_INFO-<model>.json]

Writes results/checks/gguf_laptop_<file stem>.json (sha256 of each, and whether they match).  Exit 0 either way:
a difference is a finding to report, not a reason to stop the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--build-info", default=None)
    ap.add_argument("--key", default="gguf_quant_sha256", help="which sha256 in BUILD_INFO (gguf_bf16_sha256 for BF16)")
    a = ap.parse_args()
    g = Path(a.gguf)
    res = {"file": str(g), "bytes": g.stat().st_size, "sha256": sha256(g)}
    if a.ref and Path(a.ref).exists():
        res["ref"] = {"file": a.ref, "sha256": sha256(Path(a.ref))}
        res["identical_to_ref"] = res["ref"]["sha256"] == res["sha256"]
    if a.build_info and Path(a.build_info).exists():
        bi = json.loads(Path(a.build_info).read_text())
        want = bi.get(a.key)
        res["build_info"] = {"file": a.build_info, a.key: want, "built_on": "Param Rudra (before 5 Dec)"}
        res["identical_to_build_info"] = want == res["sha256"]
    out = ROOT / "results" / "checks" / f"gguf_laptop_{g.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0)


if __name__ == "__main__":
    main()
