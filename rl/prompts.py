"""Prompt rendering shared by the CPU sampler and the GPU trainer.

The prompt is rendered ONCE, in Python, with the Hugging Face tokenizer and chat template of the
checkpoint we train (date fixed, see config.CHAT_DATE).  The token ids, not the text, are handed
to llama.cpp, and the same ids are stored with every rollout, so mu and pi condition on exactly
the same tokens.  scripts/check_day1.py verifies that llama.cpp's own tokenisation of the text
gives the same ids.

The shared prefix (system prompt + schema [+ few-shot block]) is the longest common prefix of the
token ids of all tasks; it is computed, not assumed, so a BPE merge across the boundary cannot
make the prefix and the suffix disagree with the full prompt.
"""
from __future__ import annotations

import json
from pathlib import Path

import config
from rl.envutil import load_env

_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = load_env(config.ENV_FILE)
    return _ENV


def render_messages(task: dict) -> list:
    return env().render_prompt(task)


def load_tokenizer(hf_dir: Path | str = config.HF_DIR):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(hf_dir))


def prompt_text(tok, task: dict) -> str:
    return tok.apply_chat_template(render_messages(task), add_generation_prompt=True, tokenize=False,
                                   date_string=config.CHAT_DATE)


def prompt_ids(tok, task: dict) -> list:
    ids = tok.apply_chat_template(render_messages(task), add_generation_prompt=True, tokenize=True,
                                  date_string=config.CHAT_DATE)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def common_prefix(seqs: list) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        x = seqs[0][i]
        if any(s[i] != x for s in seqs):
            return i
    return n


def build_prompt_file(tasks: list, out: Path, tok=None, prefix_from: list | None = None) -> dict:
    """Write prompts.json for the sampler.  The prefix is the LCP over `prefix_from` (default: all
    tasks of the environment), so the train and the held-out runs share exactly the same prefix."""
    tok = tok or load_tokenizer()
    ids = {t["task_id"]: prompt_ids(tok, t) for t in tasks}
    ref = prefix_from or tasks
    ref_ids = [ids.get(t["task_id"]) or prompt_ids(tok, t) for t in ref]
    P = common_prefix(ref_ids + list(ids.values()))
    prefix = ref_ids[0][:P]
    doc = {
        "prefix_ids": prefix,
        "tasks": [{"task_id": t["task_id"], "suffix_ids": ids[t["task_id"]][P:], "text": prompt_text(tok, t)}
                  for t in tasks],
        "meta": {"chat_date": config.CHAT_DATE, "hf_dir": str(config.HF_DIR), "n_prefix": P,
                 "env": env().describe() if hasattr(env(), "describe") else {}},
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc))
    return doc


def full_prompt_ids(prompts_doc: dict) -> dict:
    """task_id -> full prompt ids (prefix + suffix), from a prompts.json document."""
    pre = prompts_doc["prefix_ids"]
    return {t["task_id"]: pre + t["suffix_ids"] for t in prompts_doc["tasks"]}
