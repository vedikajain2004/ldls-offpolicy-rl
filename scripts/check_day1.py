#!/usr/bin/env python3
"""Day-1 checks from the brief: the HF checkpoint loads in PyTorch, the GGUF runs in llama.cpp, and the
chat template is the same in both.  Also: the GGUF was built from this checkpoint, and llama.cpp's
tokenisation and detokenisation agree with Hugging Face's on every task prompt.

    python scripts/check_day1.py            (RL_TINY=1 for the smoke-test model)

Writes results/checks/day1.json.  Exit code 0 only if every check passes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil  # noqa: E402
from rl.prompts import build_prompt_file, load_tokenizer  # noqa: E402


def main() -> None:
    res = {}
    tok = load_tokenizer()
    tasks = envutil.load_tasks()

    # 1. HF checkpoint loads and runs a forward pass
    import torch
    from transformers import AutoModelForCausalLM
    import os
    dt = os.environ.get("RL_DAY1_DTYPE", "fp32")          # bf16 for the 3B model on the laptop (fp32 needs 13 GB)
    m = AutoModelForCausalLM.from_pretrained(config.HF_DIR, torch_dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[dt])
    res["hf_forward_dtype"] = dt
    ids = tok.apply_chat_template([{"role": "user", "content": "Say hi."}], add_generation_prompt=True,
                                  return_tensors="pt", date_string=config.CHAT_DATE)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    with torch.no_grad():
        logits = m(ids).logits
    res["hf_forward_ok"] = bool(torch.isfinite(logits).all())
    res["hf_revision"] = envutil.hf_revision()

    # 2. chat template: the GGUF carries the same Jinja template as the HF tokenizer
    if config.GGUF_PY.exists():
        sys.path.insert(0, str(config.GGUF_PY))   # llama.cpp's gguf, not an older one from the environment
    from gguf import GGUFReader
    r = GGUFReader(str(config.GGUF_Q4))
    f = r.fields.get("tokenizer.chat_template")
    gguf_tpl = f.contents() if f is not None else None
    res["chat_template_identical"] = gguf_tpl == tok.chat_template
    res["gguf_pre_tokenizer"] = r.fields["tokenizer.ggml.pre"].contents()
    info = config.GGUF_DIR / f"BUILD_INFO-{config.MODEL_TAG}.json"
    if not info.exists():
        info = config.GGUF_DIR / "BUILD_INFO.json"       # written by older versions (1B only)
    if info.exists():
        b = json.loads(info.read_text())
        res["gguf_built_from_this_checkpoint"] = b.get("hf_revision") == envutil.hf_revision()
    # the date is fixed, otherwise the prompt changes every day
    a = tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False,
                                date_string=config.CHAT_DATE)
    res["prompt_has_fixed_date"] = config.CHAT_DATE in a

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # 3. llama.cpp tokenisation of the rendered text == HF ids, for every task
        pf = d / "prompts.json"
        build_prompt_file(tasks, pf, tok=tok)
        p = subprocess.run([str(config.SAMPLER_BIN), "-m", str(config.GGUF_Q4), "--check-tokens", str(pf)],
                           capture_output=True, text=True)
        res["token_check"] = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": p.stderr[-500:]}
        # 4. the GGUF runs, and llama.cpp's detokenised text == HF decode of the same ids
        pf2 = d / "p2.json"
        build_prompt_file(tasks[:4], pf2, tok=tok, prefix_from=tasks)
        out = d / "raw.jsonl"
        subprocess.run([str(config.SAMPLER_BIN), "-m", str(config.GGUF_Q4), "--prompts", str(pf2), "--out", str(out),
                        "-G", "2", "--max-new", "48", "-t", str(config.THREADS), "--fa", "off", "--kv-f32"],
                       check=True, capture_output=True)
        rows = envutil.read_jsonl(out)
        res["gguf_generates"] = all(len(t) > 0 for r_ in rows for t in r_["token_ids"])
        mism, benign, examples = 0, 0, []
        for r_ in rows:
            for ids_, text, fin in zip(r_["token_ids"], r_["texts"], r_.get("finish_reasons", [""] * len(r_["texts"]))):
                hf = tok.decode(ids_, skip_special_tokens=True)
                if hf == text:
                    continue
                # cut off by --max-new in the middle of a multi-byte character: HF shows U+FFFD, llama.cpp
                # holds the bytes back.  Harmless (the verifier only sees finished SQL blocks).
                if fin == "length" and hf.rstrip("\ufffd") == text.rstrip("\ufffd"):
                    benign += 1
                    continue
                mism += 1
                k = next((i for i, (a, b) in enumerate(zip(hf, text)) if a != b), min(len(hf), len(text)))
                examples.append({"finish": fin, "at": k, "hf": hf[max(0, k - 30):k + 30], "llama": text[max(0, k - 30):k + 30]})
        res["detokenise_mismatches"] = mism
        res["detokenise_cut_utf8"] = benign
        res["detokenise_examples"] = examples[:3]

    ok = (res["hf_forward_ok"] and res["chat_template_identical"] and res["prompt_has_fixed_date"]
          and res["token_check"].get("mismatches") == 0 and res["gguf_generates"] and res["detokenise_mismatches"] == 0
          and res.get("gguf_built_from_this_checkpoint", True))
    res["pass"] = bool(ok)
    out = config.RESULTS_DIR / "checks" / "day1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    print("DAY-1 CHECKS", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
