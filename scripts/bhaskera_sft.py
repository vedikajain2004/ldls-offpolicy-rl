#!/usr/bin/env python3
"""SFT baseline through Bhaskera's own trainer: fine-tune on the verifier-approved completions of a round.

Rejection-sampling fine-tuning (the non-RL baseline: keep what the verifier accepts, imitate it), run the way
the course's Bhaskera guide runs fine-tuning, with its YAML config, launcher and exporter:

  1. data      every completion of --rollouts with reward 1, as chatml rows (system + user prompt exactly as
               the sampler saw it, assistant = the completion); Bhaskera trains on assistant tokens only
  2. model     a folder of links to the HF checkpoint whose tokenizer_config.json pins the chat template's
               date to config.CHAT_DATE: Bhaskera renders prompts with the tokenizer's template and no date
               argument, and Llama 3.2's template would otherwise insert today's date. The rendered prompt is
               checked token by token against rl/prompts.py (the ids the sampler and the evaluation use).
  3. config    LoRA r/alpha/targets as in config.LORA (dropout 0, like our trainer), `passes` epochs
  4. train     python -m bhaskera.launcher.train --config <yaml> --num-workers 1 (a private local Ray on the
               job's GPU; Bhaskera resumes from its own checkpoints when a time limit cuts the job)
  5. export    bhaskera.launcher.export --latest --lora adapter -> <out>/adapter (PEFT format), which
               eval/evaluate.py converts to GGUF like every other adapter; the DCP checkpoints are then deleted.
               (With torch 2.6 Bhaskera's exporter needs a one-line shim, see below.) Steps are rounded up to a
               multiple of --save-every, because Bhaskera saves only at those steps.

    python scripts/bhaskera_sft.py --rollouts data/r0/rollouts.jsonl --out runs/sft_r1
    python eval/evaluate.py --name sft-r1 --lora runs/sft_r1/adapter --parallel 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from rl import envutil, runctl  # noqa: E402
from rl.prompts import prompt_ids, render_messages  # noqa: E402

TEMPLATE_FILES = ("tokenizer_config.json", "chat_template.jinja", "chat_template.json")


def _pin_date(tpl: str) -> str:
    return tpl.replace('strftime_now("%d %b %Y")', json.dumps(config.CHAT_DATE))


def model_folder(out: Path) -> Path:
    """Links to every file of the checkpoint, except the chat template, which is copied with its date pinned
    (it lives in tokenizer_config.json on the Hub, in chat_template.jinja when transformers 5 saved it)."""
    src_dir, d = Path(config.HF_DIR), out / "base_model"
    d.mkdir(parents=True, exist_ok=True)
    for src in src_dir.iterdir():
        if src.is_file() and src.name not in TEMPLATE_FILES and not (d / src.name).exists():
            (d / src.name).symlink_to(src.resolve())
    for f in TEMPLATE_FILES:
        src = src_dir / f
        if not src.exists():
            continue
        if f == "chat_template.jinja":
            (d / f).write_text(_pin_date(src.read_text()))
        else:
            j = json.loads(src.read_text())
            if isinstance(j.get("chat_template"), str):
                j["chat_template"] = _pin_date(j["chat_template"])
            (d / f).write_text(json.dumps(j, indent=2))
    return d


def write_data(rollouts: Path, path: Path) -> dict:
    tasks = envutil.tasks_by_id()
    n_rows = n_tasks = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in envutil.read_jsonl(rollouts):
            good = [c for c, rw in zip(r["completions"], r["rewards"]) if rw >= 1]
            n_tasks += bool(good)
            for c in good:
                f.write(json.dumps({"messages": render_messages(tasks[r["task_id"]]) + [{"role": "assistant", "content": c}]}) + "\n")
                n_rows += 1
    return {"rows": n_rows, "tasks_with_a_correct_completion": n_tasks}


def check_prompt_ids(base: Path, data: Path) -> dict:
    """The prompt Bhaskera will render (patched template, no date argument) == the ids our sampler used."""
    from transformers import AutoTokenizer
    tok_b = AutoTokenizer.from_pretrained(str(base))
    tok_o = AutoTokenizer.from_pretrained(str(config.HF_DIR))
    tasks = envutil.tasks_by_id()
    row = json.loads(data.open().readline())
    full = tok_b.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
    full = list(full["input_ids"] if hasattr(full, "keys") else full)
    tid = next(t for t, x in tasks.items() if render_messages(x) == row["messages"][:-1])
    ours = prompt_ids(tok_o, tasks[tid])
    return {"task_id": tid, "prompt_tokens": len(ours), "identical_prefix": full[:len(ours)] == ours}


def yaml_config(args, base: Path, data: Path, n_rows: int) -> tuple[dict, int]:
    rows_per_step = args.batch_size * args.grad_accum
    steps = max(1, math.ceil(args.passes * n_rows / rows_per_step))
    # Bhaskera saves only every save_interval steps (nothing extra at the end), so the last step must be one
    # of them, or the exported adapter would be an earlier checkpoint
    steps = math.ceil(steps / args.save_every) * args.save_every
    out = Path(args.out).resolve()
    cfg = {
        "model": {"name": str(base.resolve()), "dtype": "bfloat16", "attn_impl": "sdpa"},
        "data": {"name": "local", "train_path": str(data.resolve()), "format": "chatml", "seq_len": args.seq_len,
                 "pack_sequences": False, "train_on_inputs": False,
                 "cache_dir": str(Path(os.environ.get("RL_CACHE", out / "cache")) / "bhaskera-tokenized")},
        "lora": {"enabled": True, "r": config.LORA["r"], "alpha": config.LORA["alpha"], "dropout": 0.0,
                 "target_modules": list(config.LORA["targets"])},
        "training": {"lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_steps": steps,
                     "num_epochs": int(math.ceil(args.passes)) + 1, "warmup_steps": max(1, steps // 10),
                     "weight_decay": 0.0, "seed": 42, "distributed": {"strategy": "ddp"}},
        "checkpoint": {"enabled": True, "save_dir": str(out / "checkpoints"), "save_interval": args.save_every,
                       "save_interval_unit": "steps", "keep_last_n": 1, "export_hf": False},
        "monitoring": {"dashboard": False},
    }
    return cfg, steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=float, default=2.0, help="epochs over the approved completions (B2/DPO: 2)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--save-every", type=int, default=10, help="steps between Bhaskera checkpoints (resume points)")
    ap.add_argument("--dry-run", action="store_true", help="slurm/submit.py smoke test: data, model folder, config, "
                                                           "prompt check, Bhaskera's config validation; no training")
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "adapter" / "adapter_model.safetensors").exists() and (out / "summary.json").exists():
        print(f"already done: {out}/adapter")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = out / "data.jsonl"
    info = write_data(Path(args.rollouts), data)
    if not info["rows"]:
        raise SystemExit(f"no completion with reward 1 in {args.rollouts}")
    base = model_folder(out)
    check = check_prompt_ids(base, data)
    print(f"data: {info}; prompt check: {check}", flush=True)
    if not check["identical_prefix"]:
        raise SystemExit("Bhaskera's rendering of the prompt differs from the sampler's token ids")
    cfg, steps = yaml_config(args, base, data, info["rows"])
    import yaml
    cfg_path = out / "bhaskera.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    from bhaskera.config import load_config, validate_config
    validate_config(load_config(str(cfg_path)))
    print(f"config ok: {cfg_path} ({steps} steps)", flush=True)
    if args.dry_run:
        print("dry run: data, model folder, prompt ids and Bhaskera config ok")
        return

    # Ray keeps its sockets under RAY_TMPDIR, whose path must stay short (unix sockets): node-local /tmp, as in
    # Bhaskera's own submit.sh, removed when this script ends.
    env = dict(os.environ)
    ray_tmp = Path(f"/tmp/ray_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    env.update({"RAY_TMPDIR": str(ray_tmp), "RAY_DATA_DISABLE_PROGRESS_BARS": "1", "PYTHONPATH": env.get("PYTHONPATH", "")})
    env.pop("RAY_ADDRESS", None)
    cmd = [sys.executable, "-m", "bhaskera.launcher.train", "--config", str(cfg_path), "--num-workers", "1",
           "--no-dashboard", "--storage-path", str((out / "ray").resolve())]
    print("+", " ".join(cmd), flush=True)
    try:
        rc = runctl.run_children([cmd], logs=[str(out / "bhaskera_train.log")], env=env)[0]
    finally:
        shutil.rmtree(ray_tmp, ignore_errors=True)
    if rc == runctl.INCOMPLETE or (rc != 0 and runctl._flag.get("signal")):
        # SLURM's warning reached the launcher (which stops on it): the next segment resumes from Bhaskera's
        # newest complete checkpoint (every --save-every steps)
        runctl.exit_incomplete("Bhaskera training cut by the time limit; it resumes from its checkpoint")
    if rc != 0:
        sys.exit(f"Bhaskera training failed (rc={rc}); see {out / 'bhaskera_train.log'}")
    # Bhaskera's exporter calls torch.distributed.checkpoint.load(..., no_dist=True), an argument torch 2.6 (the
    # course environment since 4 Dec) does not have; without a process group, 2.6 loads without one anyway, so a
    # one-line shim drops the argument and runs Bhaskera's exporter unchanged
    shim = ("import sys, torch.distributed.checkpoint as d; _load = d.load; "
            "d.load = lambda *a, no_dist=None, **k: _load(*a, **k); "
            "from bhaskera.launcher import export; sys.exit(export.main(sys.argv[1:]))")
    exp = [sys.executable, "-c", shim, "--config", str(cfg_path), "--latest",
           "--out", str(out / "adapter"), "--lora", "adapter"]
    print("+", " ".join(exp), flush=True)
    subprocess.run(exp, check=True, env=env)
    log = (out / "bhaskera_train.log").read_text(errors="replace").splitlines()
    losses = [ln for ln in log if "loss=" in ln]
    summary = {"rollouts": args.rollouts, **info, "steps": steps, "passes": args.passes, "lr": args.lr,
               "rows_per_step": args.batch_size * args.grad_accum, "prompt_check": check,
               "first_loss_line": losses[0] if losses else None, "last_loss_line": losses[-1] if losses else None,
               "minutes": (time.time() - t0) / 60, "trainer": "bhaskera.launcher.train (Ray, 1 GPU, DDP)"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    shutil.rmtree(out / "ray", ignore_errors=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
