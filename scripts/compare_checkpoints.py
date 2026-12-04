#!/usr/bin/env python3
"""Is the checkpoint the runs used the same model as the official one?

The runs downloaded the ungated mirror unsloth/Llama-3.2-{1B,3B}-Instruct, because the gated meta-llama repos
needed an access request (day 1). Once `bash rudra/get_meta_llama.sh [1b|3b]` has fetched the official files,
this compares, as a CPU job:

  * the weights: sha256 of every *.safetensors file; if they differ, tensor by tensor (names, shapes,
    max |diff|). When the mirror's weights are no longer on disk (the 3B bonus model was deleted after its
    runs), the official files' sha256 are compared with the sha256 recorded when the runs' GGUF was built
    from them (models/gguf/BUILD_INFO*.json), or else with Hugging Face's listing of the mirror at the
    revision the runs used (MIRROR_FILES.json, written by get_meta_llama.sh)
  * the behaviour policy: if a GGUF was built from the official files into models/gguf-official/
    (RL_GGUF_DIR=models/gguf-official python scripts/build_gguf.py --hf <official dir>), its BF16 and Q4_K_M
    sha256 against the GGUF that sampled the runs; if they differ and the runs' GGUF is still on disk,
    tensor by tensor and metadata key by key
  * the official download itself: its sha256 against Hugging Face's listing (HF_FILES.json), if present
  * config.json, generation_config.json, special_tokens_map.json: keys that differ
  * the tokenizers: vocabulary, special tokens, chat template, and the token ids of every prompt
    (all tasks, rendered as rl/prompts.py renders them, fixed date) under both tokenizers, and under the
    official one against the prompt ids stored in the round-0 rollouts, i.e. what the runs actually used
  * decoding: the stored round-0 completions decode to the same text under both tokenizers

and writes results/checks/model_provenance.json (results/3b/checks/ with RL_MODEL=3b).

    python scripts/compare_checkpoints.py                   # 1B: models/hf/Llama-3.2-1B-Instruct vs meta-llama-...
    RL_MODEL=3b python scripts/compare_checkpoints.py       # 3B bonus model
    python scripts/compare_checkpoints.py --used <dir> --official <dir>

sha256 values are cached in <dir>/SHA256.json (by name, size and mtime), so a job cut off by the time limit
is quicker the second time.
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
    cache_f = p.parent / "SHA256.json"
    try:
        cache = json.loads(cache_f.read_text())
    except (OSError, ValueError):
        cache = {}
    st = p.stat()
    key = [st.st_size, st.st_mtime_ns]
    if p.name in cache and cache[p.name][:2] == key:
        return cache[p.name][2]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    cache[p.name] = key + [h.hexdigest()]
    try:
        cache_f.write_text(json.dumps(cache, indent=1))
    except OSError:
        pass
    return h.hexdigest()


def listing(p: Path) -> dict | None:
    """HF file listing written by get_model.py --hashes-out: {name: {"size", "sha256" (LFS files) | "blob_id"}}."""
    return json.loads(p.read_text())["files"] if p.exists() else None


def runs_build_info() -> dict | None:
    """BUILD_INFO of the GGUF that sampled the runs (built from config.HF_DIR's files; 3B: older name BUILD_INFO.json)."""
    for p in sorted((config.ROOT / "models" / "gguf").glob("BUILD_INFO*.json")):
        d = json.loads(p.read_text())
        if Path(d.get("hf_dir", "")).name == config.MODEL_TAG:
            return dict(d, file=str(p))
    return None


def gguf_summary(path: Path) -> tuple:
    """Tensor bytes (sha256 per tensor) and metadata values of a GGUF, through llama.cpp's own gguf-py."""
    sys.path.insert(0, str(config.GGUF_PY))
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    tensors = {t.name: (int(t.tensor_type), [int(x) for x in t.shape], hashlib.sha256(t.data.tobytes()).hexdigest())
               for t in r.tensors}
    meta = {}
    for k, f in r.fields.items():
        if k.startswith("GGUF."):
            continue
        try:
            v = f.contents()
        except Exception:          # noqa: BLE001 - any field gguf-py cannot decode: compare its raw bytes
            v = hashlib.sha256(b"".join(f.parts[i].tobytes() for i in f.data)).hexdigest()
        if isinstance(v, list) and len(v) > 8:   # token lists: compare by hash
            v = "sha256:" + hashlib.sha256(json.dumps(v, default=str).encode()).hexdigest()
        meta[k] = v
    return tensors, meta


def compare_gguf(used_info: dict | None) -> dict | None:
    new_dir = config.ROOT / "models" / "gguf-official"
    nb = new_dir / f"BUILD_INFO-{config.MODEL_TAG}.json"
    if used_info is None or not nb.exists():
        return None
    n = json.loads(nb.read_text())
    res = {"runs": {k: used_info.get(k) for k in ("gguf_bf16_sha256", "gguf_quant_sha256", "llama_cpp_commit")},
           "official": {k: n.get(k) for k in ("gguf_bf16_sha256", "gguf_quant_sha256", "llama_cpp_commit")},
           "bf16_identical": n.get("gguf_bf16_sha256") == used_info.get("gguf_bf16_sha256"),
           "quant_identical": n.get("gguf_quant_sha256") == used_info.get("gguf_quant_sha256")}
    old, new = config.ROOT / "models" / "gguf" / used_info["gguf_quant"], new_dir / n["gguf_quant"]
    if not res["quant_identical"] and old.exists() and new.exists():
        (ta, ma), (tb, mb) = gguf_summary(old), gguf_summary(new)
        res["tensors"] = len(set(ta) | set(tb))
        res["tensors_that_differ"] = sorted(k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k))
        res["metadata_that_differs"] = {k: [ma.get(k, "<absent>"), mb.get(k, "<absent>")]
                                        for k in sorted(set(ma) | set(mb)) if ma.get(k) != mb.get(k)}
        res["identical_tensors"] = not res["tensors_that_differ"]
    elif res["quant_identical"]:
        res["identical_tensors"] = True
    else:
        res["identical_tensors"] = None
        res["note"] = "the runs' GGUF is no longer on disk: only the file hashes could be compared"
    return res


def json_diff(a: Path, b: Path) -> dict:
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    keys = sorted(set(x) | set(y))
    return {k: {"used": x.get(k, "<absent>"), "official": y.get(k, "<absent>")} for k in keys if x.get(k) != y.get(k)}


def weights_of(d: Path) -> list:
    return sorted(p.name for p in d.glob("*.safetensors"))


def tensor_diff(used: Path, off: Path) -> dict:
    """Tensor-by-tensor comparison across all shards of both checkpoints."""
    from safetensors import safe_open
    fa = {f: safe_open(str(used / f), "pt") for f in weights_of(used)}
    fb = {f: safe_open(str(off / f), "pt") for f in weights_of(off)}
    ma = {n: f for f, h in fa.items() for n in h.keys()}
    mb = {n: f for f, h in fb.items() for n in h.keys()}
    names = {"only_used": sorted(set(ma) - set(mb)), "only_official": sorted(set(mb) - set(ma))}
    diff = {}
    for n in sorted(set(ma) & set(mb)):
        ta, tb = fa[ma[n]].get_tensor(n), fb[mb[n]].get_tensor(n)
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            diff[n] = {"shape": [list(ta.shape), list(tb.shape)], "dtype": [str(ta.dtype), str(tb.dtype)]}
        elif not bool((ta == tb).all()):
            diff[n] = {"max_abs_diff": float((ta.float() - tb.float()).abs().max())}
    return {"tensors": len(set(ma) | set(mb)), "tensor_names": names, "tensors_that_differ": diff,
            "identical_tensors": not diff and not names["only_used"] and not names["only_official"]}


def compare_weights(used: Path, off: Path, info: dict | None) -> dict:
    wo, wu = weights_of(off), weights_of(used)
    res: dict = {"files_official": wo, "files_used": wu}
    recorded = (info or {}).get("hf_files_sha256")   # sha256 of the files the runs' GGUF was built from
    ho = {f: sha256(off / f) for f in wo}
    res["sha256_official"] = ho
    hf = listing(off / "HF_FILES.json")              # the official repo's own listing: was the download complete?
    if hf:
        res["official_download_matches_hf_listing"] = all(hf.get(f, {}).get("sha256") == h for f, h in ho.items())
    if wu:                                           # the mirror's weights are on disk
        hu = {f: sha256(used / f) for f in wu}
        res["sha256_used"] = hu
        if recorded:
            res["used_files_are_the_ones_the_gguf_was_built_from"] = recorded == hu
        res["method"] = "sha256 of the files on disk"
        res["identical_files"] = hu == ho
        if hu == ho:
            res["identical_tensors"] = True
        else:
            res.update(tensor_diff(used, off))
            res["method"] = "tensor by tensor (files differ)"
        return res
    mirror = listing(off / "MIRROR_FILES.json")
    if mirror is not None:
        res["sha256_mirror_hf_listing"] = {f: v.get("sha256") for f, v in mirror.items() if f.endswith(".safetensors")}
    if recorded:
        hm = recorded
        res["method"] = "official files' sha256 vs the sha256 recorded when the runs' GGUF was built (" + info["file"] + ")"
    elif mirror is not None:
        hm = res["sha256_mirror_hf_listing"]
        res["method"] = "official files' sha256 vs the mirror's Hugging Face listing at the revision the runs used"
    else:
        raise SystemExit(f"{used} has no weights, and neither models/gguf/BUILD_INFO*.json nor {off}/MIRROR_FILES.json "
                         "has their sha256 (bash rudra/get_meta_llama.sh)")
    res["sha256_used"] = hm
    res["identical_files"] = hm == ho
    if hm != ho:
        raise SystemExit("the mirror's weight files differ from the official ones: fetch the mirror's weights "
                         "(bash rudra/get_meta_llama.sh does this by itself) and run again for the tensor comparison")
    res["identical_tensors"] = True
    return res


def stored_prompt_ids(data_dir: Path) -> dict:
    r0 = data_dir / "r0" / "rollouts.jsonl"
    if not r0.exists():
        return {}
    return {r["task_id"]: r["prompt_ids"] for r in envutil.read_jsonl(r0) if "prompt_ids" in r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", default=str(config.HF_DIR))
    ap.add_argument("--official", default=str(config.ROOT / "models" / "hf" / f"meta-llama-{config.MODEL_TAG}"))
    ap.add_argument("--dry-run", action="store_true", help="slurm/submit.py smoke test: inputs and imports only")
    args = ap.parse_args()
    used, off = Path(args.used), Path(args.official)
    if not weights_of(off):
        raise SystemExit(f"{off} has no *.safetensors (official files: bash rudra/get_meta_llama.sh)")
    if not (used / "tokenizer_config.json").exists():
        raise SystemExit(f"{used}/tokenizer_config.json is missing")
    info = runs_build_info()
    if not weights_of(used) and not (off / "MIRROR_FILES.json").exists() and not (info or {}).get("hf_files_sha256"):
        raise SystemExit(f"{used} has no weights and no record of their sha256")
    if args.dry_run:
        print("dry run: both checkpoints present")
        return
    from transformers import AutoTokenizer

    def meta(d: Path) -> dict:
        return {"dir": str(d), **{k.lower(): (d / k).read_text().strip() if (d / k).exists() else None
                                  for k in ("SOURCE", "REVISION")}}
    res: dict = {"model": config.MODEL_TAG, "used": meta(used), "official": meta(off)}
    # 1. weights
    res["weights"] = compare_weights(used, off, info)
    res["gguf"] = compare_gguf(info)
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
    stored = stored_prompt_ids(config.DATA_DIR)
    same, same_stored, n_stored, first_diff = 0, 0, 0, []
    for t in tasks:
        tid = t.get("task_id", t.get("id"))
        a, b = prompt_ids(ta, t), prompt_ids(tb, t)
        if a == b:
            same += 1
        elif len(first_diff) < 3:
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            first_diff.append({"task_id": tid, "at": k, "used": a[k:k + 5], "official": b[k:k + 5]})
        if tid in stored:
            n_stored += 1
            same_stored += stored[tid] == b
    res["prompts"] = {"tasks": len(tasks), "identical_token_ids": same, "examples_of_differences": first_diff,
                      "round0_stored_prompts": n_stored, "official_equals_stored": same_stored}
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
                             and res["tokenizer"]["chat_template_identical"] and same == len(tasks)
                             and same_stored == n_stored
                             and (res["gguf"] is None or res["gguf"]["identical_tensors"] is not False))
    out = config.RESULTS_DIR / "checks" / "model_provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("weights", "gguf", "tokenizer", "prompts", "same_model")}, indent=1)[:4000])
    print(f"written {out}")


if __name__ == "__main__":
    main()
