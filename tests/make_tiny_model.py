#!/usr/bin/env python3
"""Build a tiny Llama-3-style model for CPU smoke tests (no Hugging Face download needed).

It has the real Llama-3 tokenizer (rebuilt from llama.cpp's models/ggml-vocab-llama-bpe.gguf, so
convert_hf_to_gguf.py recognises it as "llama-bpe") and the real Llama-3.2 chat template, but only
2 layers of width 256.  Optionally (--sft-steps) it is trained for a few minutes on the gold SQL of
the train split so that the RL pipeline sees real, non-constant rewards.

    python tests/make_tiny_model.py --out models/tiny-hf --sft-steps 600
    # then: python scripts/build_gguf.py --hf models/tiny-hf --out models/tiny  (F16 + Q4_K_M)

The real project uses meta-llama/Llama-3.2-1B-Instruct; nothing in the pipeline is specific to
this tiny model except its size.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def build_tokenizer(vocab_gguf: Path, template: str):
    if config.GGUF_PY.exists():
        sys.path.insert(0, str(config.GGUF_PY))   # llama.cpp's gguf, not an older one from the environment
    from gguf import GGUFReader
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    r = GGUFReader(str(vocab_gguf))
    toks = r.fields["tokenizer.ggml.tokens"].contents()
    types = r.fields["tokenizer.ggml.token_type"].contents()
    merges = r.fields["tokenizer.ggml.merges"].contents()
    toks = list(toks)
    # the vocab file uses Llama-3.0 names for some special tokens; Llama-3.2 renamed them
    for i, name in {128004: "<|finetune_right_pad_id|>", 128008: "<|eom_id|>", 128010: "<|python_tag|>"}.items():
        toks[i] = name
    vocab = {t: i for i, t in enumerate(toks) if types[i] == 1}       # normal tokens go in the BPE model
    merges = [tuple(m.split(" ", 1)) for m in merges]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True, fuse_unk=False, byte_fallback=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(LLAMA3_SPLIT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    from tokenizers import AddedToken
    special = [AddedToken(toks[i], special=True, normalized=False) for i in range(len(toks)) if types[i] != 1]
    tk.add_special_tokens(special)
    tk.post_processor = processors.TemplateProcessing(
        single="<|begin_of_text|> $A", pair="<|begin_of_text|> $A <|begin_of_text|> $B:1",
        special_tokens=[("<|begin_of_text|>", 128000)])
    hf = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                 pad_token="<|finetune_right_pad_id|>", clean_up_tokenization_spaces=True,
                                 model_max_length=131072)
    hf.chat_template = template
    assert hf.convert_tokens_to_ids("<|eot_id|>") == 128009
    assert hf.convert_tokens_to_ids("<|finetune_right_pad_id|>") == 128004 and len(hf) == 128256
    return hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", default=str(ROOT / "third_party" / "llama.cpp"))
    ap.add_argument("--out", default=str(ROOT / "models" / "tiny-hf"))
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--sft-steps", type=int, default=0, help="SFT steps on train-split gold SQL (0 = random weights)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

    lc = Path(args.llama_cpp)
    template = (lc / "models" / "templates" / "meta-llama-Llama-3.2-3B-Instruct.jinja").read_text()
    tok = build_tokenizer(lc / "models" / "ggml-vocab-llama-bpe.gguf", template)

    torch.manual_seed(args.seed)
    cfg = LlamaConfig(
        vocab_size=128256, hidden_size=args.hidden, intermediate_size=2 * args.hidden,
        num_hidden_layers=args.layers, num_attention_heads=4, num_key_value_heads=2, head_dim=args.hidden // 4,
        max_position_embeddings=131072, rms_norm_eps=1e-5, rope_theta=500000.0,
        rope_scaling={"rope_type": "llama3", "factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                      "original_max_position_embeddings": 8192},
        tie_word_embeddings=True, bos_token_id=128000, eos_token_id=[128001, 128008, 128009],
        pad_token_id=128004, torch_dtype="bfloat16", initializer_range=0.02)
    model = LlamaForCausalLM(cfg)

    if args.sft_steps:
        sft(model, tok, args.sft_steps, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    GenerationConfig(bos_token_id=128000, eos_token_id=[128001, 128008, 128009], do_sample=True,
                     temperature=1.0, top_p=1.0).save_pretrained(out)
    print(f"wrote {out}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")


def sft(model, tok, steps: int, seed: int) -> None:
    """A few minutes of supervised training on '```sql\\n<gold>\\n```' so rewards are not all zero."""
    import torch
    from rl.prompts import prompt_ids
    from rl.envutil import load_tasks

    rng = random.Random(seed)
    tasks = [t for t in load_tasks() if t["split"] == "train"]
    data = []
    for t in tasks:
        p = prompt_ids(tok, t)
        c = tok.encode(f"```sql\n{t['gold_sql']}\n```", add_special_tokens=False) + [128009]
        data.append((p, c))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    model.train()
    for step in range(steps):
        batch = rng.sample(data, 8)
        L = max(len(p) + len(c) for p, c in batch)
        ids = torch.full((8, L), 128004)
        lab = torch.full((8, L), -100)
        att = torch.zeros((8, L), dtype=torch.long)
        for i, (p, c) in enumerate(batch):
            s = p + c
            ids[i, :len(s)] = torch.tensor(s)
            lab[i, len(p):len(s)] = torch.tensor(c)
            att[i, :len(s)] = 1
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state      # logits only where needed
        sel = lab[:, 1:] != -100
        logits = model.lm_head(h[:, :-1][sel]).float()
        loss = torch.nn.functional.cross_entropy(logits, lab[:, 1:][sel])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"  sft step {step:4d}  loss {loss.item():.3f}", flush=True)
    model.eval()


if __name__ == "__main__":
    main()
