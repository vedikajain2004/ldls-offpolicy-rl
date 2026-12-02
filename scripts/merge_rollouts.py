#!/usr/bin/env python3
"""Merge rollout shards (several laptops, or the processes of scripts/sample_shards.py) into one round file.

    # laptop k of 3:  python scripts/sample.py --split train --round 0 --grammar --shard k/3 --out data/r0/shard_k.jsonl
    python scripts/merge_rollouts.py data/r0/shard_0.jsonl data/r0/shard_1.jsonl data/r0/shard_2.jsonl --out data/r0/rollouts.jsonl

Grammar mask ids are local to each sampler run, so they are remapped into one merged mask table.  All
shards must come from the same model file, settings, round and LoRA (checked).  Shards may come from
different CPUs; run check C1 on each laptop's own shard, on that laptop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.envutil import read_jsonl, write_jsonl  # noqa: E402

SAME = ("model_sha256", "settings", "round", "lora_sha256", "grammar", "grammar_trigger", "chat_date", "fa", "kv_f32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    rows, merged_masks, metas, prompts = [], [], [], None
    for sp in map(Path, args.shards):
        meta = json.loads(sp.with_suffix(".sampler.json").read_text())
        metas.append(meta)
        ref = metas[0]
        for k in SAME:
            if meta.get(k) != ref.get(k) and k in meta:
                sys.exit(f"{sp}: sampler field {k!r} differs from {args.shards[0]} - cannot merge")
        remap = {}
        if meta.get("masks_file"):
            for m in json.loads((sp.parent / meta["masks_file"]).read_text()):
                remap[m["id"]] = len(merged_masks)
                merged_masks.append({**m, "id": len(merged_masks)})
        pdoc = json.loads((sp.parent / meta["prompts_file"]).read_text())
        if prompts is None:
            prompts = pdoc
        else:
            assert pdoc["prefix_ids"] == prompts["prefix_ids"], "shards use different shared prefixes"
            prompts["tasks"] += pdoc["tasks"]
        for r in read_jsonl(sp):
            if "mask_ids" in r:
                r["mask_ids"] = [[remap[x] if x >= 0 else -1 for x in c] for c in r["mask_ids"]]
            rows.append(r)
    merged = {**metas[0], "shards": [{"file": s, "seed": m["seed"], "shard": m.get("shard")} for s, m in zip(args.shards, metas)],
              "prompts_file": out.with_suffix(".prompts.json").name,
              "masks_file": out.with_suffix(".masks.json").name if merged_masks else None}
    for r in rows:
        r["sampler"] = {**r["sampler"], "masks_file": merged["masks_file"], "prompts_file": merged["prompts_file"]}
    write_jsonl(out, rows)
    out.with_suffix(".sampler.json").write_text(json.dumps(merged, indent=2))
    out.with_suffix(".prompts.json").write_text(json.dumps(prompts))
    if merged_masks:
        out.with_suffix(".masks.json").write_text(json.dumps(merged_masks))
    print(f"merged {len(rows)} tasks from {len(args.shards)} shards -> {out}")


if __name__ == "__main__":
    main()
