#!/usr/bin/env python3
"""Prepass (GPU, teacher-forced, no sampling): per-token log-probs of stored rollouts under
    pi_ref  = the base model (adapter disabled)                       -> KL term, DPO reference
    pi_old  = the policy at the start of the round (--old-adapter)    -> trust-region ratio, importance weight
In round 1 pi_old = pi_ref (no adapter), so it is computed once.

Both the grammar-masked and the unmasked log-probs are stored, so the trainer can apply the sampler's
mask or not (A2 analysis) without another GPU job.

    python -m rl.prepass --rollouts data/r0/rollouts.jsonl --out data/r0/prepass_base.pt
    python -m rl.prepass --rollouts data/r1/rollouts.jsonl data/r0/rollouts.jsonl \
           --old-adapter runs/r1_pg/adapter --out data/r1/prepass_r1.pt
    RL_TINY=1 python -m rl.prepass ... --dry-run       # CPU smoke test (2 micro-batches)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl.data import load_items, masks_file_of  # noqa: E402
from rl import runctl  # noqa: E402
from rl.logprobs import HeadFP32, backbone_and_head, completion_logprobs, length_buckets, load_mask_table, make_batch  # noqa: E402


def load_policy(adapter: str | None, device: str, dtype, qlora: bool = False, backend: str = "auto"):
    from rl.policy import build_policy
    model, info = build_policy(device, dtype, trainable=False, init_adapter=adapter, qlora=qlora, backend=backend)
    return model, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--old-adapter", default=None, help="PEFT adapter dir of the start-of-round policy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384, help="tokens per micro-batch (padded)")
    ap.add_argument("--max-items", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="CPU, first 2 micro-batches only")
    ap.add_argument("--qlora", action=argparse.BooleanOptionalAction, default=config.QLORA,
                    help="NF4 base via Bhaskera (default on for RL_MODEL=3b); must match training")
    ap.add_argument("--backend", default="auto", choices=["auto", "bhaskera", "hf"])
    ap.add_argument("--fresh", action="store_true", help="ignore a finished or partial output and recompute")
    args = ap.parse_args()

    out_path = Path(args.out)
    partial = out_path.with_name(out_path.name + ".partial")
    if out_path.exists() and not args.fresh and not args.dry_run:
        print(f"{out_path} already exists; nothing to do (use --fresh to recompute)")
        return
    clock = runctl.Clock()
    device = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.time()
    model, pinfo = load_policy(args.old_adapter, device, dtype, qlora=args.qlora, backend=args.backend)
    pad = 128004
    _, lm_head = backbone_and_head(model)
    head = HeadFP32(lm_head)
    n_vocab = lm_head.weight.shape[0]

    result = {"meta": {"hf_dir": str(config.HF_DIR), "old_adapter": args.old_adapter, "device": device,
                       "dtype": str(dtype), "rollouts": args.rollouts, "qlora": args.qlora,
                       "policy": {k: v for k, v in pinfo.items() if not k.startswith("_")}}, "lp": {}}
    if partial.exists() and not args.fresh and not args.dry_run:      # resume after a time-limit stop
        result["lp"] = torch.load(partial, weights_only=False)["lp"]
        print(f"resuming: {len(result['lp'])} completions already done", flush=True)

    def save_partial():
        tmp = partial.with_name(partial.name + ".tmp")
        torch.save({"lp": result["lp"]}, tmp)
        tmp.replace(partial)

    for path in args.rollouts:
        items = [it for it in load_items(path) if it["key"] not in result["lp"]]
        mf = masks_file_of(path)
        masks = load_mask_table(mf, n_vocab, device) if mf and mf.exists() else None
        batches = length_buckets(items, args.max_tokens, args.max_items)
        if args.dry_run:
            batches = batches[:2]
        for bi, idx in enumerate(batches):
            its = [items[i] for i in idx]
            b = make_batch(its, pad, device)
            with torch.no_grad():
                if args.old_adapter:
                    old, old_un = completion_logprobs(model, b, head=head, masks=masks, return_unmasked=True)
                    with model.disable_adapter():   # pi_ref = the base (bf16, or NF4 with --qlora)
                        ref, ref_un = completion_logprobs(model, b, head=head, masks=masks, return_unmasked=True)
                else:
                    ref, ref_un = completion_logprobs(model, b, head=head, masks=masks, return_unmasked=True)
                    old, old_un = ref, ref_un
            for j, it in enumerate(its):
                n = len(it["token_ids"])
                result["lp"][it["key"]] = {k: v[j, :n].float().cpu() for k, v in
                                           dict(ref=ref, ref_un=ref_un, old=old, old_un=old_un).items()}
            if bi % 20 == 0:
                print(f"{Path(path).name}: batch {bi + 1}/{len(batches)}", flush=True)
            clock.tick()
            if not args.dry_run and clock.should_stop():
                save_partial()
                runctl.exit_incomplete(f"{len(result['lp'])} completions done: {clock.reason()}")
            if not args.dry_run and (bi % 100 == 99 or clock.every(3, "partial")):
                save_partial()             # survives a hard kill: loses <= 3 minutes
    result["meta"]["seconds"] = time.time() - t0
    result["meta"]["n_completions"] = len(result["lp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.save(result, tmp)
    tmp.replace(out_path)
    if partial.exists():
        partial.unlink()
    print(json.dumps(result["meta"], indent=1))


if __name__ == "__main__":
    main()
