#!/usr/bin/env python3
"""Is the checkpoint the runs used the same model as the official one?

The runs downloaded unsloth/Llama-3.2-1B-Instruct, an ungated mirror of meta-llama/Llama-3.2-1B-Instruct,
because the gated repo needed an access request (day 1). Once rudra/get_meta_llama.sh has fetched the
official files, this compares, as a CPU job:

  * the weights: sha256 of model.safetensors; if they differ, tensor by tensor (names, shapes, max |diff|)
  * config.json and generation_config.json: keys that differ
  * the tokenizers: vocabulary, special tokens, chat template, and the token ids of every prompt the runs
    used (all tasks, rendered exactly as rl/prompts.py renders them, fixed date)
  * decoding: the stored round-0 completions decode to the same text under both tokenizers

and writes results/checks/model_provenance.json.

    python scripts/compare_checkpoints.py [--used models/hf/Llama-3.2-1B-Instruct]
                                          [--official models/hf/meta-llama-Llama-3.2-1B-Instruct]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil  # noqa: E402
from rl.prompts import prompt_ids  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def json_diff(a: Path, b: Path) -> dict:
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    keys = sorted(set(x) | set(y))
    return {k: {"used": x.get(k, "<absent>"), "official": y.get(k, "<absent>")} for k in keys if x.get(k) != y.get(k)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", default=str(config.HF_DIR))
    ap.add_argument("--official", default=str(config.ROOT / "models" / "hf" / "meta-llama-Llama-3.2-1B-Instruct"))
    ap.add_argument("--dry-run", action="store_true", help="slurm/submit.py smoke test: inputs and imports only")
    args = ap.parse_args()
    used, off = Path(args.used), Path(args.official)
    for d in (used, off):
        if not (d / "model.safetensors").exists():
            raise SystemExit(f"{d}/model.safetensors is missing (official files: bash rudra/get_meta_llama.sh)")
    if args.dry_run:
        print("dry run: both checkpoints present")
        return
    from transformers import AutoTokenizer

    res: dict = {"used": {"dir": str(used), "source": (used / "SOURCE").read_text().strip() if (used / "SOURCE").exists() else None,
                          "revision": (used / "REVISION").read_text().strip() if (used / "REVISION").exists() else None},
                 "official": {"dir": str(off), "source": (off / "SOURCE").read_text().strip() if (off / "SOURCE").exists() else None,
                              "revision": (off / "REVISION").read_text().strip() if (off / "REVISION").exists() else None}}
    # 1. weights
    ha, hb = sha256(used / "model.safetensors"), sha256(off / "model.safetensors")
    res["weights"] = {"sha256_used": ha, "sha256_official": hb, "identical_file": ha == hb}
    if ha != hb:
        from safetensors import safe_open
        diff, names = {}, None
        with safe_open(str(used / "model.safetensors"), "pt") as fa, safe_open(str(off / "model.safetensors"), "pt") as fb:
            na, nb = set(fa.keys()), set(fb.keys())
            names = {"only_used": sorted(na - nb), "only_official": sorted(nb - na)}
            for n in sorted(na & nb):
                ta, tb = fa.get_tensor(n), fb.get_tensor(n)
                if ta.shape != tb.shape or ta.dtype != tb.dtype:
                    diff[n] = {"shape": [list(ta.shape), list(tb.shape)], "dtype": [str(ta.dtype), str(tb.dtype)]}
                elif not bool((ta == tb).all()):
                    diff[n] = {"max_abs_diff": float((ta.float() - tb.float()).abs().max())}
        res["weights"].update({"tensor_names": names, "tensors_that_differ": diff,
                               "identical_tensors": not diff and not names["only_used"] and not names["only_official"]})
    else:
        res["weights"]["identical_tensors"] = True
    # 2. configs
    for f in ("config.json", "generation_config.json", "special_tokens_map.json"):
        if (used / f).exists() and (off / f).exists():
            res[f] = json_diff(used / f, off / f)
    # 3. tokenizers
    ta, tb = AutoTokenizer.from_pretrained(str(used)), AutoTokenizer.from_pretrained(str(off))
    va, vb = ta.get_vocab(), tb.get_vocab()
    res["tokenizer"] = {
        "vocab_identical": va == vb, "vocab_size": [len(va), len(vb)],
        "special_tokens": {k: [getattr(ta, k, None), getattr(tb, k, None)]
                           for k in ("bos_token", "eos_token", "pad_token", "unk_token")
                           if getattr(ta, k, None) != getattr(tb, k, None)},
        "chat_template_identical": ta.chat_template == tb.chat_template,
    }
    tasks = envutil.load_tasks()
    same, first_diff = 0, []
    for t in tasks:
        a, b = prompt_ids(ta, t), prompt_ids(tb, t)
        if a == b:
            same += 1
        elif len(first_diff) < 3:
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            first_diff.append({"task_id": t.get("task_id", t.get("id")), "at": k, "used": a[k:k + 5], "official": b[k:k + 5]})
    res["prompts"] = {"tasks": len(tasks), "identical_token_ids": same, "examples_of_differences": first_diff}
    # 4. decoding of what the runs generated
    r0 = config.DATA_DIR / "r0" / "rollouts.jsonl"
    if r0.exists():
        n = d = 0
        for r in envutil.read_jsonl(r0):
            for ids in r["token_ids"]:
                n += 1
                d += ta.decode(ids) == tb.decode(ids)
        res["round0_completions_decode_identical"] = {"completions": n, "identical": d}
    res["same_model"] = bool(res["weights"]["identical_tensors"] and res["tokenizer"]["vocab_identical"]
                             and res["tokenizer"]["chat_template_identical"] and same == len(tasks))
    out = config.RESULTS_DIR / "checks" / "model_provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("weights", "tokenizer", "prompts", "same_model")}, indent=1)[:3000])
    print(f"written {out}")


if __name__ == "__main__":
    main()
