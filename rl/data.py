"""Rollout files -> training items (one per completion) and DPO pairs, keyed so prepass outputs line up."""
from __future__ import annotations

import json
from pathlib import Path

from rl.envutil import read_jsonl


def file_id(path) -> str:
    """Stable id of a rollout file: '<folder>/<file>' (e.g. 'r0/rollouts.jsonl'), so rounds never collide."""
    p = Path(path)
    return f"{p.parent.name}/{p.name}"


def completion_key(path, row_idx: int, ci: int) -> str:
    return f"{file_id(path)}|{row_idx}|{ci}"


def load_items(path) -> list:
    """Every completion of a rollout file as a dict (prompt_ids, token_ids, mu, mask_ids, reward, group)."""
    items = []
    for ri, row in enumerate(read_jsonl(path)):
        G = len(row["completions"])
        for ci in range(G):
            y = row["token_ids"][ci]
            if not y:
                continue
            items.append({
                "key": completion_key(path, ri, ci), "file": str(path), "row": ri, "ci": ci,
                "task_id": row["task_id"], "group": f"{file_id(path)}|{row['task_id']}",
                "prompt_ids": row["prompt_ids"], "token_ids": y,
                "mu": row["behavior_logprobs"][ci],
                "mu_unmasked": row.get("unmasked_logprobs", [None] * G)[ci],
                "mask_ids": row.get("mask_ids", [None] * G)[ci],
                "reward": float(row["rewards"][ci]), "text": row["completions"][ci],
                "round": row.get("sampler", {}).get("round"),
            })
    return items


def masks_file_of(path) -> Path | None:
    p = Path(path)
    s = json.loads(p.with_suffix(".sampler.json").read_text()) if p.with_suffix(".sampler.json").exists() else {}
    if s.get("masks_file"):
        return p.parent / s["masks_file"]
    return None


def groups_with_signal(items: list) -> dict:
    """group -> items, only groups whose rewards are not all equal (0 < k < G): the others give no gradient."""
    groups: dict = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    return {g: its for g, its in groups.items() if len({it["reward"] for it in its}) > 1}


def load_pairs(path, items_by_key: dict) -> list:
    """pairs_tok.jsonl (scripts/calibrate_round.py) -> list of (chosen_item, rejected_item)."""
    out = []
    for p in read_jsonl(path):
        out.append((items_by_key[p["chosen_key"]], items_by_key[p["rejected_key"]]))
    return out
