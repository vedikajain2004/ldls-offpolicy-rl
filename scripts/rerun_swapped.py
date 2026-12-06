#!/usr/bin/env python3
"""Rerun a sampling run that swapped, and check that the rerun reproduces it token for token (README: swap reruns).

A run whose `.run.json` says `"swapped": true` (the system wrote pages to swap while it ran) has invalid timings by
the project's rule and is rerun. Its completions should not change: the sampler draws from one random stream per
(seed, task, completion), and its numerics do not depend on the thread count (C1), so the rerun must give the same
token ids and the same log μ. This script runs the rerun and records the comparison.

    # an evaluation, rerun in place: the old output moves to <eval dir>/swapped/, the command writes it again
    python scripts/rerun_swapped.py --eval pg-r1 -- python eval/evaluate.py --name pg-r1 --lora runs/r1_pg/adapter.gguf

    # a sampling run that other steps used (training data): the rerun writes elsewhere and the old one stays
    python scripts/rerun_swapped.py --old data/r0/rollouts.jsonl --new data/r0-rerun/rollouts.jsonl --tag r0 -- \\
        python scripts/sample_shards.py ... --out data/r0-rerun/rollouts.jsonl

Writes results/rerun/<tag>.json (results/3b/rerun with RL_MODEL=3b): tasks, completions with identical token ids,
text and log μ, both runs' swap flags and wall times, and for an evaluation both pass@1 values.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil  # noqa: E402


def rows(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:          # newline-split only (see scripts/sample.py)
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["task_id"]] = r
    return out


def run_info(jsonl: Path) -> dict:
    """swap flag and wall time of a sampling run: its own .run.json, or its shards' (sample_shards.py)."""
    f = jsonl.with_suffix(".run.json")
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    shards = d.get("shards") or []
    if shards:
        out = {"swapped": any(s.get("swapped") for s in shards), "wall_s": max(s.get("wall_s", 0) for s in shards)}
        pages = [s.get("swap_out_pages") for s in shards]
    else:
        out = {"swapped": d.get("swapped"), "wall_s": d.get("wall_s")}
        pages = [d.get("swap_out_pages")]
    if all(x is not None for x in pages):
        out["swap_out_pages"] = sum(pages)
    return out


def meminfo() -> dict:
    """The lines of /proc/meminfo that say where memory went (MB), and swap-outs so far."""
    keys = ("MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "Shmem", "SwapTotal", "SwapFree")
    out = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in keys:
                out[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    out["pswpout"] = envutil.swap_out_pages()
    try:                                             # when the (WSL) kernel booted: its memory limit is set then
        btime = next(int(ln.split()[1]) for ln in open("/proc/stat") if ln.startswith("btime"))
        out["boot_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(btime))
    except (OSError, StopIteration):
        pass
    return out


def evict_page_cache(roots) -> int:
    """Drop the page cache of large files under roots (posix_fadvise DONTNEED; no root needed).

    A full page cache makes the kernel reclaim memory while the sampler runs, and with the default swappiness part
    of that is idle processes' memory written to swap; the swap flag then marks the run although the sampler
    itself never waited on swap. Starting with the cache empty keeps the memory free for the run."""
    n = 0
    seen = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in (".git", "proc")]
            for fn in files:
                f = os.path.join(d, fn)
                try:
                    if os.path.islink(f) or os.path.getsize(f) < (256 << 10):
                        continue
                    fd = os.open(f, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        n += 1
                    finally:
                        os.close(fd)
                except OSError:
                    pass
    return n


def cache_roots() -> list:
    roots = [config.ROOT, config.ROOT.parent, Path.home() / ".cache", Path(sys.prefix)]
    m = config.ROOT / "models"
    if m.exists():
        roots.append(m.resolve())
    if os.environ.get("LDLS"):
        roots.append(Path(os.environ["LDLS"]) / "laptop-run")
    return roots


def compare(old: Path, new: Path) -> dict:
    a, b = rows(old), rows(new)
    common = sorted(set(a) & set(b))
    n = same_ids = same_text = same_lp = 0
    diff_tasks = []
    for t in common:
        ra, rb = a[t], b[t]
        for g in range(max(len(ra["token_ids"]), len(rb["token_ids"]))):
            n += 1
            ia = ra["token_ids"][g] if g < len(ra["token_ids"]) else None
            ib = rb["token_ids"][g] if g < len(rb["token_ids"]) else None
            same_ids += ia == ib
            same_text += (ra["completions"][g] if g < len(ra["completions"]) else None) == \
                         (rb["completions"][g] if g < len(rb["completions"]) else None)
            same_lp += (ra["behavior_logprobs"][g] if g < len(ra["behavior_logprobs"]) else None) == \
                       (rb["behavior_logprobs"][g] if g < len(rb["behavior_logprobs"]) else None)
            if ia != ib and t not in diff_tasks:
                diff_tasks.append(t)
    return {"tasks_old": len(a), "tasks_new": len(b), "tasks_common": len(common), "completions": n,
            "identical_token_ids": same_ids, "identical_text": same_text, "identical_logprobs": same_lp,
            "identical": len(a) == len(b) == len(common) and same_ids == same_text == same_lp == n,
            "tasks_that_differ": diff_tasks[:20]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", help="an evaluation's name: rerun in place (old output kept in .../swapped/)")
    ap.add_argument("--old", help="output of the run that swapped (with --new)")
    ap.add_argument("--new", help="where the command writes the rerun")
    ap.add_argument("--tag", help="name of the record (default: the evaluation's name)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- the command that reruns it")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd or not (a.eval or (a.old and a.new)):
        ap.error("give --eval NAME or --old/--new, then -- the command")
    rec_dir = config.RESULTS_DIR / "rerun"
    rec_dir.mkdir(parents=True, exist_ok=True)
    tag = a.tag or (f"eval-{a.eval}" if a.eval else Path(a.new).parent.name)
    old_res = None
    if a.eval:
        new = config.DATA_DIR / "eval" / f"{a.eval}.jsonl"
        keep = new.parent / "swapped"
        old = keep / new.name
        res = config.RESULTS_DIR / "eval" / f"{a.eval}.json"
        if not old.exists():                         # first attempt: move the swapped run aside (a retry finds it there)
            if not new.exists():
                sys.exit(f"{new} does not exist")
            keep.mkdir(exist_ok=True)
            for f in sorted(new.parent.glob(f"{a.eval}.*")):
                if f.is_file():
                    shutil.move(str(f), keep / f.name)
            if res.exists():
                shutil.move(str(res), keep / f"{a.eval}.result.json")
        else:                                        # a retry: clear a half-written rerun
            for f in sorted(new.parent.glob(f"{a.eval}.*")):
                if f.is_file():
                    f.unlink()
        rf = keep / f"{a.eval}.result.json"
        old_res = json.loads(rf.read_text()) if rf.exists() else None
    else:
        old, new = Path(a.old), Path(a.new)
        if not old.exists():
            sys.exit(f"{old} does not exist")
        for f in sorted(new.parent.glob(f"{new.stem}.*")) if new.parent.exists() else []:   # an earlier attempt's
            if f.is_file():
                f.unlink()
    attempts = []
    for attempt in range(1, 4):                      # a rerun must not swap either: up to three attempts
        n = evict_page_cache(cache_roots())
        before = meminfo()
        print(f"rerun (attempt {attempt}; page cache of {n} files dropped; memory MB {before}):", " ".join(cmd),
              flush=True)
        rc = subprocess.run(cmd).returncode
        after = meminfo()
        attempts.append({"before": before, "after": after, "swap_out_pages": after["pswpout"] - before["pswpout"],
                         "swapped": run_info(new).get("swapped")})
        print(f"memory MB after: {after}", flush=True)
        if rc != 0:
            sys.exit(f"the rerun failed (rc={rc})")
        if not run_info(new).get("swapped") or attempt == 3:
            break
        print("the rerun swapped: once more", flush=True)
        for f in sorted(new.parent.glob(f"{new.stem}.*")):   # its output, so the next attempt starts fresh
            if f.is_file():
                f.unlink()
    rel = lambda x: os.path.relpath(Path(x).resolve(), config.ROOT)      # noqa: E731
    rec = {"tag": tag, "old": rel(old), "new": rel(new), "command": " ".join(cmd), "attempts": attempt,
           "memory": attempts,
           "old_run": run_info(old), "new_run": run_info(new), **compare(old, new)}
    if a.eval:
        new_res = json.loads((config.RESULTS_DIR / "eval" / f"{a.eval}.json").read_text())
        rec.update({"pass@1_old": old_res.get("pass@1") if old_res else None, "pass@1_new": new_res.get("pass@1"),
                    "pass@8_old": old_res.get("pass@8") if old_res else None, "pass@8_new": new_res.get("pass@8")})
    (rec_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "tasks_that_differ"}, indent=1))
    if rec["new_run"].get("swapped"):
        sys.exit("the rerun swapped in all three attempts (record written; see its memory field)")


if __name__ == "__main__":
    main()
