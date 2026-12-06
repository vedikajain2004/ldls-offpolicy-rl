#!/usr/bin/env python3
"""Part A driver: render prompts -> run the C++ sampler -> score with the Lec27 verifier -> write rollouts.

    # round 0, train split, A1 + grammar (A2), 8 completions per task
    python scripts/sample.py --split train --round 0 --grammar --out data/r0/rollouts.jsonl
    # naive baseline for the timing table (a few tasks are enough)
    python scripts/sample.py --split train --mode naive --limit 10 --out data/bench/naive.jsonl
    # round 1 with an adapter on top of the Q4_K_M base
    python scripts/sample.py --split train --round 1 --grammar --lora runs/r1_pg/adapter.gguf --out data/r1/rollouts.jsonl

Output rows extend the Lec27 rollout row (task_id, model, temperature, max_tokens, completions), so
lab/tools/calibrate.py and mine_pairs.py read them unchanged.  Added fields:
    token_ids          completion tokens only (incl. the end-of-turn token when the model stopped)
    behavior_logprobs  log mu(y_t | x, y_<t) under the full sampling chain (masked, if --grammar)
    rewards            verifier score per completion
    sampler            model file, quantization, settings, round, seed (+ grammar, LoRA, commits)
    prompt_ids         the exact prompt tokens (prefix + suffix) both mu and pi condition on
    unmasked_logprobs, mask_ids   only with --grammar (see grammars/sql_answer.gbnf)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import runctl  # noqa: E402
from rl import envutil  # noqa: E402
from rl.prompts import build_prompt_file, load_tokenizer  # noqa: E402

_SHA_CACHE: dict = {}


def file_sha(p: Path) -> str:
    key = (str(p), p.stat().st_mtime, p.stat().st_size)
    if key not in _SHA_CACHE:
        cache = p.with_suffix(p.suffix + ".sha256")
        if cache.exists() and cache.stat().st_mtime >= p.stat().st_mtime:
            _SHA_CACHE[key] = cache.read_text().strip()
        else:
            _SHA_CACHE[key] = envutil.sha256_file(p)
            try:
                cache.write_text(_SHA_CACHE[key])
            except OSError:
                pass
    return _SHA_CACHE[key]


def _complete_lines(raw: Path) -> set:
    """task ids of complete lines; a half-written last line (killed mid-write) is cut off."""
    if not raw.exists():
        return set()
    good, ids = [], set()
    # split on "\n" only: str.splitlines() also splits on U+2028/U+2029/U+0085, which a completion may contain
    for line in raw.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            good.append(line)
            ids.add(r["task_id"])
        except Exception:
            break
    raw.write_text("".join(x + "\n" for x in good))
    return ids


def _append_part(part_raw: Path, raw: Path, acc_masks: list, grammar: bool) -> list:
    """Append a part's finished tasks to raw, remapping its grammar mask ids into the accumulated table."""
    if not part_raw.exists():
        return []
    remap = {}
    pm = Path(str(part_raw) + ".masks.json")
    if grammar and pm.exists():
        index = {(m["type"], tuple(m["ids"])): m["id"] for m in acc_masks}
        for m in json.loads(pm.read_text()):
            key = (m["type"], tuple(m["ids"]))
            if key not in index:
                index[key] = len(acc_masks)
                acc_masks.append({"id": len(acc_masks), "type": m["type"], "ids": m["ids"]})
            remap[m["id"]] = index[key]
    ids = []
    with raw.open("a") as f:
        for line in part_raw.read_text(encoding="utf-8").split("\n"):    # "\n" only (see _complete_lines)
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                break
            if "mask_ids" in r:
                if any(x >= 0 and x not in remap for c in r["mask_ids"] for x in c):
                    break        # its masks never reached the table (killed in between): redo this task
                r["mask_ids"] = [[remap[x] if x >= 0 else -1 for x in c] for c in r["mask_ids"]]
            f.write(json.dumps(r) + "\n")
            ids.append(r["task_id"])
    return ids


def _sum_summaries(ss: list) -> dict:
    out = dict(ss[0])
    for k, v in ss[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in (
                "G", "max_new", "seed", "threads", "prefix_tokens", "flash_attn", "lora_scale", "grammar_verified"):
            out[k] = sum(s.get(k, 0) for s in ss)
    out["n_tasks"] = sum(s["n_tasks"] for s in ss)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"])
    ap.add_argument("--task-file", default=None, help="jsonl of tasks to use (e.g. a calibration keep set)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default=None, help="K/N: this laptop takes every N-th task starting at K "
                                                     "(merge with scripts/merge_rollouts.py)")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--mode", default="a1", choices=["a1", "naive"])
    ap.add_argument("--grammar", action="store_true", help="A2: grammar-constrained answer block")
    ap.add_argument("--lora", default=None, help="GGUF LoRA adapter (round >= 1)")
    ap.add_argument("--model", default=str(config.GGUF_Q4))
    ap.add_argument("-G", type=int, default=config.SAMPLER["G"])
    ap.add_argument("--max-new", type=int, default=config.SAMPLER["max_new_tokens"])
    ap.add_argument("--seed", type=int, default=None, help="default: 1000 + round (+ 100000 k in replicate k)")
    ap.add_argument("--threads", type=int, default=config.THREADS)
    ap.add_argument("--kv-unified", action=argparse.BooleanOptionalAction, default=config.ENGINE["kv_unified"])
    ap.add_argument("--fa", default=config.ENGINE["fa"], choices=["auto", "on", "off"])
    ap.add_argument("--no-repack", action="store_true")
    # --mmap / --no-mmap (Python 3.14 refuses a BooleanOptionalAction whose own name starts with --no-)
    ap.add_argument("--mmap", action=argparse.BooleanOptionalAction, default=not config.ENGINE["no_mmap"])
    ap.add_argument("--kv-f32", action=argparse.BooleanOptionalAction, default=config.ENGINE["kv_f32"],
                    help="f32 KV cache (default; --no-kv-f32 = f16)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--grammar-verify", type=int, default=0, help="debug: re-check N mask-cache hits")
    ap.add_argument("--fresh", action="store_true",
                    help="start over even if an interrupted run of the same command left partial output")
    args = ap.parse_args()
    args.no_mmap = not args.mmap

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else 1000 + args.round + config.SEED_OFFSET   # replicate k: +100000 k
    all_tasks = envutil.load_tasks()
    if args.task_file:
        keep = {t["task_id"] for t in envutil.read_jsonl(args.task_file)}
        tasks = [t for t in all_tasks if t["task_id"] in keep]
    else:
        tasks = [t for t in all_tasks if args.split == "all" or t["split"] == args.split]
    if args.limit:                     # before sharding: the shards split the same limited set
        tasks = tasks[: args.limit]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        tasks = tasks[k::n]

    tok = load_tokenizer()
    prompts_path = out.with_suffix(".prompts.json")
    doc = build_prompt_file(tasks, prompts_path, tok=tok, prefix_from=all_tasks)
    print(f"{len(tasks)} tasks, shared prefix {len(doc['prefix_ids'])} tokens, "
          f"suffix {min(len(t['suffix_ids']) for t in doc['tasks'])}-{max(len(t['suffix_ids']) for t in doc['tasks'])} tokens")

    raw = out.with_suffix(".raw.jsonl")
    # ---- resume: an interrupted run of the SAME command continues where it stopped.  Every completion has its
    # own random stream (seed, task, g), so the result is identical to an uninterrupted run.
    sig = {"model": str(Path(args.model).resolve()), "model_size": Path(args.model).stat().st_size,
           "lora": str(args.lora), "lora_size": Path(args.lora).stat().st_size if args.lora else 0,
           "mode": args.mode, "grammar": args.grammar, "G": args.G, "max_new": args.max_new, "seed": seed,
           "fa": args.fa, "kv_f32": args.kv_f32, "kv_unified": args.kv_unified, "no_repack": args.no_repack,
           "greedy": args.greedy, "tasks": [t["task_id"] for t in tasks], "prefix": len(doc["prefix_ids"])}
    sig_path = out.with_suffix(".resume.json")
    acc_masks_path = Path(str(raw) + ".masks.json")
    parts_path = out.with_suffix(".parts.json")
    if (not args.fresh and out.exists() and out.with_suffix(".run.json").exists() and sig_path.exists()
            and json.loads(sig_path.read_text()) == sig):
        print(f"{out} is already complete (same command); nothing to do.  --fresh resamples it.")
        return
    if not args.fresh and out.exists() and not raw.exists():
        sys.exit(f"{out} exists from a different command or settings; use --fresh or another --out")
    if args.fresh or not raw.exists():
        for p_ in (raw, acc_masks_path, parts_path):
            if p_.exists():
                p_.unlink()
        sig_path.write_text(json.dumps(sig))
    elif not sig_path.exists() or json.loads(sig_path.read_text()) != sig:
        sys.exit(f"{raw} exists from a different command or settings; use --fresh or another --out")
    done = _complete_lines(raw)
    acc_masks = json.loads(acc_masks_path.read_text()) if acc_masks_path.exists() else []
    parts = json.loads(parts_path.read_text()) if parts_path.exists() else []
    # a job killed without warning (node failure, shorter limit) leaves its part file behind: keep its tasks
    for left in sorted(out.parent.glob(f"{out.stem}.part*.raw.jsonl")):
        got = [t for t in _append_part(left, raw, acc_masks, args.grammar) if t not in done]
        if got:
            print(f"recovered {len(got)} tasks from {left.name} (its job was killed)", flush=True)
            parts.append({"interrupted": True, "task_ids": got})
        acc_masks_path.write_text(json.dumps(acc_masks))
        parts_path.write_text(json.dumps(parts))
        for f in (left, Path(str(left) + ".masks.json"), Path(str(left) + ".summary.json"),
                  out.parent / left.name.replace(".raw.jsonl", ".prompts.json")):
            f.unlink(missing_ok=True)
        done = _complete_lines(raw)
    remaining = [t for t in doc["tasks"] if t["task_id"] not in done]
    if done:
        print(f"resuming: {len(done)} tasks already sampled, {len(remaining)} to go", flush=True)
    if remaining:
        part_prompts = out.with_suffix(f".part{len(parts)}.prompts.json")
        part_prompts.write_text(json.dumps({**doc, "tasks": remaining}))
        part_raw = out.with_suffix(f".part{len(parts)}.raw.jsonl")
        cmd = [config.SAMPLER_BIN, "-m", args.model, "--prompts", part_prompts, "--out", part_raw, "--mode", args.mode,
               "-G", args.G, "--max-new", args.max_new, "--seed", seed, "-t", args.threads, "--fa", args.fa]
        if args.grammar:
            cmd += ["--grammar", config.GRAMMAR_FILE, "--grammar-trigger", config.GRAMMAR_TRIGGER]
        if args.lora:
            cmd += ["--lora", args.lora]
        if args.grammar_verify:
            cmd += ["--grammar-verify", args.grammar_verify]
        for flag, on in (("--kv-unified", args.kv_unified), ("--no-repack", args.no_repack), ("--no-mmap", args.no_mmap),
                         ("--kv-f32", args.kv_f32), ("--greedy", args.greedy)):
            if on:
                cmd.append(flag)
        clock = runctl.Clock(min_margin=45)     # a stop loses at most the task in progress
        try:
            run = envutil.run_measured(cmd, log_path=out.with_suffix(".sampler.log"), clock=clock)
        except (RuntimeError, KeyboardInterrupt) as e:
            got = _append_part(part_raw, raw, acc_masks, args.grammar)       # keep every finished task
            acc_masks_path.write_text(json.dumps(acc_masks))
            parts.append({"interrupted": True, "task_ids": got})             # its timings are lost: not timed
            parts_path.write_text(json.dumps(parts))
            for f in (part_prompts, part_raw, Path(str(part_raw) + ".masks.json")):
                if f.exists():
                    f.unlink()
            if isinstance(e, envutil.Interrupted):
                runctl.note_progress(len(got))
                runctl.exit_incomplete(f"{len(done) + len(got)}/{len(tasks)} tasks sampled")
            sys.exit(f"sampling stopped after {len(done) + len(got)}/{len(tasks)} tasks; rerun the same command "
                     f"to resume.\n{e}")
        got = _append_part(part_raw, raw, acc_masks, args.grammar)
        acc_masks_path.write_text(json.dumps(acc_masks))
        parts.append({"summary": json.loads(Path(str(part_raw) + ".summary.json").read_text()), "run": run,
                      "task_ids": got})
        parts_path.write_text(json.dumps(parts))
        for f in (part_prompts, part_raw, Path(str(part_raw) + ".summary.json"), Path(str(part_raw) + ".masks.json")):
            if f.exists():
                f.unlink()
    timed = [p_ for p_ in parts if not p_.get("interrupted")]
    if not timed:
        sys.exit("nothing sampled")
    summary = _sum_summaries([p_["summary"] for p_ in timed])
    timed_ids = {t for p_ in timed for t in p_["task_ids"]}
    run = {"peak_rss_gb": max(p_["run"]["peak_rss_gb"] for p_ in timed),
           "swapped": any(p_["run"]["swapped"] for p_ in timed), "wall_s": sum(p_["run"]["wall_s"] for p_ in timed),
           "segments": len(parts), "interrupted_segments": len(parts) - len(timed)}
    pages = [p_["run"].get("swap_out_pages") for p_ in timed]
    run["swap_out_pages"] = sum(pages) if all(x is not None for x in pages) else None
    if len(timed) < len(parts):
        print(f"note: {len(tasks) - len(timed_ids)} tasks came from an interrupted job; throughput figures use "
              f"only the {len(timed_ids)} tasks whose job finished", flush=True)
    if run["swapped"]:
        print("WARNING: the system swapped during sampling; timings are not valid -> rerun (project rule)")
    if run["peak_rss_gb"] > 4.5:
        print(f"WARNING: peak RSS {run['peak_rss_gb']:.2f} GB is over the 4.5 GB budget")

    masks_file = None
    if args.grammar:
        masks_file = out.with_suffix(".masks.json")
        shutil.copy2(acc_masks_path, masks_file)

    model_path = Path(args.model)
    sampler = {
        "model_file": model_path.name, "model_sha256": file_sha(model_path), "quantization": "Q4_K_M"
        if "Q4_K_M" in model_path.name else model_path.stem.split("-")[-1],
        "settings": {**{k: v for k, v in config.SAMPLER.items()}, "G": args.G, "max_new_tokens": args.max_new,
                     "temperature": 1.0 if not args.greedy else 0.0, "greedy": args.greedy},
        "mode": args.mode, "kv_unified": args.kv_unified, "flash_attn": args.fa, "no_repack": args.no_repack, "kv_f32": args.kv_f32, "no_mmap": args.no_mmap, "model_family": config.MODEL, "threads": args.threads,
        "grammar": str(config.GRAMMAR_FILE.relative_to(config.ROOT)) if args.grammar else None,
        "grammar_trigger": config.GRAMMAR_TRIGGER if args.grammar else None,
        "masks_file": masks_file.name if masks_file else None,
        "lora": Path(args.lora).name if args.lora else None, "lora_path": str(args.lora) if args.lora else None,
        "lora_sha256": file_sha(Path(args.lora)) if args.lora else None,
        "round": args.round, "seed": seed, "shard": args.shard, "llama_cpp_commit": envutil.llama_cpp_commit(),
        "hf_revision": envutil.hf_revision(), "chat_date": config.CHAT_DATE,
        "env": doc["meta"].get("env", {}), "prompts_file": prompts_path.name,
    }
    out.with_suffix(".sampler.json").write_text(json.dumps(sampler, indent=2))

    env = envutil.load_env(config.ENV_FILE)
    by_id = {t["task_id"]: t for t in tasks}
    full_ids = {t["task_id"]: doc["prefix_ids"] + t["suffix_ids"] for t in doc["tasks"]}
    rows, n_c, n_ok, n_fmt, gen_tokens, n_len = [], 0, 0.0, 0, 0, 0
    n_c_timed = gen_timed = 0
    raw_rows = {r["task_id"]: r for r in envutil.read_jsonl(raw)}
    for r in [raw_rows[t["task_id"]] for t in tasks]:
        task = by_id[r["task_id"]]
        texts = r["texts"]
        rewards, fmt = [], []
        for c in texts:
            if args.no_score:
                rewards.append(0.0); fmt.append(None); continue
            s, info, _ = envutil.safe_reward(env, c, task)
            rewards.append(float(s)); fmt.append(bool(info.get("format_ok", False)))
        row = {
            "task_id": r["task_id"], "model": f"{config.MODEL_TAG}-Q4_K_M" + (f"+{Path(args.lora).stem}" if args.lora else ""),
            "temperature": sampler["settings"]["temperature"], "max_tokens": args.max_new, "completions": texts,
            "token_ids": r["token_ids"], "behavior_logprobs": r["behavior_logprobs"], "rewards": rewards,
            "format_ok": fmt, "finish_reasons": r["finish_reasons"], "split": task["split"], "tier": task["tier"],
            "prompt_ids": full_ids[r["task_id"]], "sampler": sampler, "timing": r.get("timing", {}),
        }
        if args.grammar:
            row["unmasked_logprobs"] = r["unmasked_logprobs"]
            row["mask_ids"] = r["mask_ids"]
        rows.append(row)
        n_c += len(texts); n_ok += sum(rewards); n_fmt += sum(bool(x) for x in fmt)
        if r["task_id"] in timed_ids:
            n_c_timed += len(texts); gen_timed += sum(len(t) for t in r["token_ids"])
        gen_tokens += sum(len(t) for t in r["token_ids"]); n_len += sum(f == "length" for f in r["finish_reasons"])
    envutil.write_jsonl(out, rows)

    hours = summary["total_ms"] / 3.6e6
    stats = {
        "out": str(out), "mode": args.mode, "grammar": args.grammar, "lora": args.lora, "round": args.round,
        "G": args.G, "threads": args.threads, "kv_unified": args.kv_unified, "tasks": len(rows), "completions": n_c, "mean_reward": n_ok / max(1, n_c), "format_ok": n_fmt / max(1, n_c),
        "truncated_at_max_new": n_len / max(1, n_c), "generated_tokens": gen_tokens,
        "rollouts_per_hour": n_c_timed / hours if hours > 0 else None,
        "prefill_tokens_per_task": (summary["prefill_tokens"]) / max(1, len(timed_ids)),
        "prefill_tokens_per_task_excl_prefix": (summary["prefill_tokens"] - summary["prefix_prefill_tokens"]) / max(1, len(timed_ids)),
        "decode_tok_per_s": summary["decode_tokens"] / (summary["decode_ms"] / 1000) if summary["decode_ms"] else None,
        "generated_tok_per_s": gen_timed / (summary["total_ms"] / 1000),
        "timed_tasks": len(timed_ids), "segments": run["segments"], "interrupted_segments": run["interrupted_segments"],
        "peak_rss_gb": run["peak_rss_gb"], "swapped": run["swapped"], "swap_out_pages": run["swap_out_pages"],
        "wall_s": run["wall_s"], "sampler_summary": summary,
    }
    out.with_suffix(".run.json").write_text(json.dumps(stats, indent=2))
    for f in (raw, acc_masks_path, parts_path):        # resume scratch: everything is in <out> now
        if f.exists():
            f.unlink()
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items() if k != "sampler_summary"}, indent=1))


if __name__ == "__main__":
    main()
