#!/usr/bin/env python3
"""sha256 of each *.safetensors in an HF model folder against Hugging Face's published listing (HF_FILES.json from
scripts/get_model.py --hashes-out, or SHA256.json).  Exit 1 on a mismatch (e.g. a copy that was cut short).

    python rudra/laptop/check_hf.py models/hf/Llama-3.2-1B-Instruct
"""
import hashlib
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
want = {}
if (d / "HF_FILES.json").exists():
    want = {k: v.get("sha256") for k, v in json.loads((d / "HF_FILES.json").read_text())["files"].items()
            if k.endswith(".safetensors")}
elif (d / "SHA256.json").exists():
    want = {k: v for k, v in json.loads((d / "SHA256.json").read_text()).items() if k.endswith(".safetensors")}
bad = 0
for f in sorted(d.glob("*.safetensors")):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    ok = want.get(f.name) == h.hexdigest()
    bad += not ok
    print(f.name, h.hexdigest(), "OK" if ok else f"DIFFERS from {want.get(f.name)}")
sys.exit(1 if bad or not want else 0)
