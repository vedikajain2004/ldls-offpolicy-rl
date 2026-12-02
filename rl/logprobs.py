"""Teacher-forced per-token log-probabilities of completions under a PyTorch policy (pi_theta, pi_old, pi_ref).

Only the completion positions go through the LM head, in float32 (bf16 logits alone would add
~1e-2 of noise to every log-prob, the same order as the quantisation gap we want to measure).

Grammar masks (A2): if a completion was sampled with the grammar, `mask_ids[t] >= 0` names the
allowed set at step t (table written by the sampler).  With `masks` given, the log-prob at those
steps is normalised over the allowed set only, exactly like the sampler's stored mu.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def backbone_and_head(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model   # PEFT: LoRA layers stay active
    return m.model, m.lm_head


class HeadFP32:
    """float32 copy of the (frozen) LM head, made once."""
    def __init__(self, head):
        self.w = head.weight.detach().float()
        self.b = head.bias.detach().float() if getattr(head, "bias", None) is not None else None

    def __call__(self, h):
        out = h.float() @ self.w.T
        return out + self.b if self.b is not None else out


def load_mask_table(path, n_vocab: int, device) -> torch.Tensor:
    """masks.json -> bool tensor [n_masks, n_vocab], True = allowed."""
    rows = json.loads(Path(path).read_text())
    table = torch.zeros((len(rows), n_vocab), dtype=torch.bool)
    for r in rows:
        ids = torch.tensor(r["ids"], dtype=torch.long)
        if r["type"] == "allow":
            table[r["id"], ids] = True
        else:
            table[r["id"]] = True
            table[r["id"], ids] = False
    return table.to(device)


def make_batch(items: list, pad_id: int, device):
    """items: dicts with prompt_ids, token_ids (and optionally mask_ids).  Right-padded batch."""
    L = max(len(it["prompt_ids"]) + len(it["token_ids"]) for it in items)
    T = max(len(it["token_ids"]) for it in items)
    B = len(items)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    tgt = torch.zeros((B, T), dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.long)      # position whose hidden state predicts target t
    cmask = torch.zeros((B, T), dtype=torch.float32)
    gmask = torch.full((B, T), -1, dtype=torch.long)
    for b, it in enumerate(items):
        p, y = it["prompt_ids"], it["token_ids"]
        s = p + y
        ids[b, :len(s)] = torch.tensor(s)
        att[b, :len(s)] = 1
        n = len(y)
        tgt[b, :n] = torch.tensor(y)
        pos[b, :n] = torch.arange(len(p) - 1, len(p) - 1 + n)
        cmask[b, :n] = 1.0
        if it.get("mask_ids") is not None:
            gmask[b, :n] = torch.tensor(it["mask_ids"])
    return {k: v.to(device) for k, v in dict(ids=ids, att=att, tgt=tgt, pos=pos, mask=cmask, gmask=gmask).items()}


def completion_logprobs(model, batch: dict, head=None, masks: torch.Tensor | None = None,
                        return_unmasked: bool = False):
    """[B, T] log pi(y_t | x, y_<t) at temperature 1 (zeros on padding)."""
    backbone, lm_head = backbone_and_head(model)
    head = head or lm_head
    h = backbone(input_ids=batch["ids"], attention_mask=batch["att"]).last_hidden_state
    sel = batch["mask"].bool()
    b_idx = torch.arange(h.shape[0], device=h.device).unsqueeze(1).expand_as(batch["pos"])[sel]
    hs = h[b_idx, batch["pos"][sel]]                       # [N, H]
    logits = head(hs)                                      # [N, V]
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    tgt = batch["tgt"][sel]
    picked = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits, -1)
    lp_un = picked - lse
    lp = lp_un
    if masks is not None:
        g = batch["gmask"][sel]
        has = g >= 0
        if has.any():
            allowed = masks[g[has]]                        # [M, V]
            lse_m = torch.logsumexp(logits[has].masked_fill(~allowed, float("-inf")), -1)
            lp = lp_un.clone()
            lp[has] = picked[has] - lse_m
    out = torch.zeros(batch["mask"].shape, dtype=lp.dtype, device=h.device)
    out[sel] = lp
    if return_unmasked:
        out_un = torch.zeros_like(out)
        out_un[sel] = lp_un
        return out, out_un
    return out


def length_buckets(items: list, max_tokens: int, max_items: int) -> list:
    """Group indices into micro-batches of similar length (fewer padded tokens)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]) + len(items[i]["token_ids"]))
    batches, cur, cur_len = [], [], 0
    for i in order:
        n = len(items[i]["prompt_ids"]) + len(items[i]["token_ids"])
        if cur and (len(cur) >= max_items or max(cur_len, n) * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, n)
    if cur:
        batches.append(cur)
    return batches
