#!/usr/bin/env python3
"""Check C5 (after GPU round 1): the adapter converted to GGUF behaves like the HF model with the adapter merged.

  * greedy outputs on 20 prompts: llama.cpp (Q4_K_M base + --lora adapter.gguf) vs the HF model (base + adapter
    merged).  Exact-match agreement, mean matching-prefix length, verifier-score agreement.
  * perplexity of each on a fixed sample: the gold answers of the 40 held-out tasks (teacher-forced), plus the
    same for the base model without adapter, so the quantisation gap itself is visible.

HF side, --hf-mode teacher (default): one teacher-forced forward pass over llama.cpp's greedy output.  Two
greedy decoders produce the same sequence exactly when HF's argmax equals llama.cpp's token at every position,
so exact agreement and the common-prefix length are the same numbers a second generation would give, at the
cost of one forward pass.  --hf-mode generate runs HF generate() instead (CPU, slow).

Stages (so the 3B HF side can run as a short teacher-forced GPU job; the GPU never samples):
    --stage all     laptop, 1B:  everything (HF in fp32 on CPU)
    --stage llama   laptop:      llama.cpp greedy + perplexity  -> runs/<r>/c5/llama.json
    --stage hf      Rudra:       HF teacher-forced side + comparison (bf16 on GPU)

    python tests/test_c5_roundtrip.py --adapter runs/r1_pg/adapter --gguf-adapter runs/r1_pg/adapter.gguf
    python tests/test_c5_roundtrip.py --adapter runs/r1_pg/adapter --merged-gguf runs/r1_pg/merged-Q4_K_M.gguf
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from rl import envutil  # noqa: E402
from rl.logprobs import completion_logprobs, make_batch  # noqa: E402
from rl.prompts import build_prompt_file, load_tokenizer  # noqa: E402

EOS = [128001, 128008, 128009]


def cut(seq: list) -> list:
    for i, t in enumerate(seq):
        if t in EOS:
            return seq[: i + 1]
    return seq


def select_tasks(n: int):
    tasks = envutil.load_tasks()
    tr, ho = [t for t in tasks if t["split"] == "train"], [t for t in tasks if t["split"] == "heldout"]
    sel = (tr[:: max(1, len(tr) // (n // 2))][: n // 2] + ho[:: max(1, len(ho) // (n - n // 2))])[:n]
    return tasks, sel, ho


def sampler_flags():
    e = config.ENGINE
    f = ["-t", config.THREADS, "--fa", e["fa"]]
    f += ["--kv-f32"] if e["kv_f32"] else []
    f += ["--kv-unified"] if e["kv_unified"] else []
    f += ["--no-mmap"] if e["no_mmap"] else []
    return f


def stage_llama(args, tmp: Path) -> dict:
    tok = load_tokenizer()
    tasks, sel, ho = select_tasks(args.n)
    doc = build_prompt_file(sel, tmp / "prompts.json", tok=tok, prefix_from=tasks)
    full = {t["task_id"]: doc["prefix_ids"] + t["suffix_ids"] for t in doc["tasks"]}
    model_gguf = args.merged_gguf or config.GGUF_Q4
    lora = None if args.merged_gguf else args.gguf_adapter
    raw = tmp / "greedy.raw.jsonl"
    cmd = [config.SAMPLER_BIN, "-m", model_gguf, "--prompts", tmp / "prompts.json", "--out", raw, "-G", "1",
           "--greedy", "--max-new", args.max_new, *sampler_flags()] + (["--lora", lora] if lora else [])
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
    greedy = {r["task_id"]: cut(r["token_ids"][0]) for r in envutil.read_jsonl(raw)}

    doc2 = build_prompt_file(ho, tmp / "ppl_prompts.json", tok=tok, prefix_from=tasks)
    fixture = [{"task_id": t["task_id"],
                "token_ids": [tok.encode(f"```sql\n{t['gold_sql']}\n```", add_special_tokens=False) + [128009]]} for t in ho]

    def llama_ppl(gguf, lora_path):
        envutil.write_jsonl(tmp / "fixture.jsonl", fixture)
        c = [config.SAMPLER_BIN, "-m", gguf, "--prompts", tmp / "ppl_prompts.json", "--rescore", tmp / "fixture.jsonl",
             "--out", tmp / "fixture.rescored.jsonl", "--rescore-limit", "0", *sampler_flags()]
        c += ["--lora", lora_path] if lora_path else []
        subprocess.run([str(x) for x in c], check=True, capture_output=True)
        lps = [x for r in envutil.read_jsonl(tmp / "fixture.rescored.jsonl") for cc in r["behavior_logprobs"] for x in cc]
        return math.exp(-sum(lps) / len(lps))

    out = {"path": "B (merged)" if args.merged_gguf else "A (--lora)", "prompts": [t["task_id"] for t in sel],
           "prompt_ids": {k: full[k] for k in greedy}, "greedy": greedy,
           "ppl_prompt_ids": {t["task_id"]: doc2["prefix_ids"] + t["suffix_ids"] for t in doc2["tasks"]},
           "ppl_fixture": {f["task_id"]: f["token_ids"][0] for f in fixture},
           "ppl": {"llama_adapter": llama_ppl(model_gguf, lora), "llama_base_q4": llama_ppl(config.GGUF_Q4, None)}}
    (tmp / "llama.json").write_text(json.dumps(out))
    return out


def stage_hf(args, tmp: Path, L: dict) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"auto": torch.bfloat16 if device == "cuda" else torch.float32, "bf16": torch.bfloat16,
             "fp32": torch.float32}[args.dtype]
    base = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype=dtype).to(device).eval()
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload().eval()   # QLoRA: merged into bf16 base
    tok = load_tokenizer()
    env = envutil.load_env(config.ENV_FILE)
    tasks = {t["task_id"]: t for t in envutil.load_tasks()}
    rows, exact, pref, agree = [], 0, [], 0
    for tid in L["prompts"]:
        p, y = L["prompt_ids"][tid], L["greedy"][tid]
        if args.hf_mode == "generate":
            ids = torch.tensor([p], device=device)
            with torch.no_grad():
                g = merged.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=args.max_new,
                                    eos_token_id=EOS, pad_token_id=128004)
            h = cut(g[0, len(p):].tolist())
            k = 0
            while k < min(len(h), len(y)) and h[k] == y[k]:
                k += 1
            same = h == y
        else:
            b = make_batch([{"prompt_ids": p, "token_ids": y}], 128004, device)
            from rl.logprobs import backbone_and_head
            bb, head = backbone_and_head(merged)
            with torch.no_grad():
                hs = bb(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state[0, b["pos"][0, :len(y)]]
                am = head(hs).float().argmax(-1).tolist()
            k = 0
            while k < len(y) and am[k] == y[k]:
                k += 1
            same = k == len(y)
            h = y[:k] + ([am[k]] if k < len(y) else [])
        exact += same
        pref.append(k / max(len(y), 1))
        ra = envutil.safe_reward(env, tok.decode(y, skip_special_tokens=True), tasks[tid])[0]
        rows.append({"task_id": tid, "llama_len": len(y), "common_prefix": k, "identical": same, "llama_reward": ra})
        if args.hf_mode == "generate":
            agree += ra == envutil.safe_reward(env, tok.decode(h, skip_special_tokens=True), tasks[tid])[0]

    def hf_ppl(model):
        items = [{"prompt_ids": L["ppl_prompt_ids"][t], "token_ids": y} for t, y in L["ppl_fixture"].items()]
        lp, n = 0.0, 0
        for i in range(0, len(items), 4):
            b = make_batch(items[i:i + 4], 128004, device)
            with torch.no_grad():
                x = completion_logprobs(model, b)
            lp += (x * b["mask"]).sum().item()
            n += int(b["mask"].sum().item())
        return math.exp(-lp / n)

    ppl = dict(L["ppl"])
    ppl["hf_merged"] = hf_ppl(merged)
    del merged
    base = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype=dtype).to(device).eval()
    ppl["hf_base"] = hf_ppl(base)
    n = len(rows)
    res = {"path": L["path"], "hf_mode": args.hf_mode, "hf_dtype": str(dtype), "prompts": n,
           "greedy_exact_agreement": exact / n, "mean_common_prefix_frac": sum(pref) / n,
           "perplexity_on_heldout_gold": ppl, "per_prompt": rows}
    if args.hf_mode == "generate":
        res["verifier_score_agreement"] = agree / n
    else:   # identical sequences score identically; a diverging one is counted as disagreement (conservative)
        res["verifier_score_agreement_lower_bound"] = exact / n
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="PEFT adapter dir")
    ap.add_argument("--gguf-adapter", default=None, help="path A: adapter.gguf on the Q4_K_M base")
    ap.add_argument("--merged-gguf", default=None, help="path B: merged and re-quantised model")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=config.SAMPLER["max_new_tokens"])
    ap.add_argument("--stage", default="all", choices=["all", "llama", "hf"])
    ap.add_argument("--hf-mode", default="teacher", choices=["teacher", "generate"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--dry-run", action="store_true", help="slurm/submit.py smoke test: check inputs and imports only")
    args = ap.parse_args()
    if args.dry_run:
        import peft, transformers  # noqa: F401
        need = [Path(args.adapter)] + ([Path(args.adapter).parent / "c5" / "llama.json"] if args.stage == "hf" else [])
        missing = [str(p) for p in need if not p.exists()]
        print("dry run:", "missing " + ", ".join(missing) if missing else "inputs present, imports ok")
        sys.exit(1 if missing else 0)
    tmp = Path(args.adapter).parent / "c5"
    tmp.mkdir(parents=True, exist_ok=True)
    L = stage_llama(args, tmp) if args.stage in ("all", "llama") else json.loads((tmp / "llama.json").read_text())
    if args.stage == "llama":
        print(f"llama.cpp side written to {tmp / 'llama.json'}; run --stage hf where the HF model fits")
        return
    res = stage_hf(args, tmp, L)
    out = config.RESULTS_DIR / "checks" / f"c5_roundtrip_{Path(args.adapter).parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_prompt"}, indent=1))


if __name__ == "__main__":
    main()
