"""Build pi_theta / pi_old / pi_ref on the Bhaskera Stack (the course's fine-tuning stack).

Bhaskera 3.0 (github.com/dcll-iiitd/Bhaskera) provides the model side of fine-tuning: loading with
structural introspection, LoRA targeting, QLoRA (NF4 + double quant, DDP-only), fp32 LoRA master
weights on single-GPU/DDP, its fused AdamW, and HF export with LoRA merged.  Its RL trainer is not
released yet ("next phase" in its README), so the RL objective (rl/losses.py) runs in our own loop
(rl/train.py) on top of a model that Bhaskera built.

Settings forced here, and why:
  attn_impl sdpa            identical kernels in the prepass and in training (no flash-attn build needed)
  use_liger_kernel false    Liger swaps RMSNorm/RoPE/SwiGLU kernels; pi must be the plain bf16 model
  fused_linear_ce false     we need per-token log-probs, not a fused mean cross-entropy
  strategy ddp              single GPU; keeps LoRA in fp32 and is required for QLoRA

Without Bhaskera installed (a laptop), the same model is built with plain transformers + PEFT
(backend "hf"); config.json of every run records which backend built it.
"""
from __future__ import annotations

import json
import logging
import os

import torch
from pathlib import Path

import config

log = logging.getLogger(__name__)


def bhaskera_available() -> bool:
    try:
        import bhaskera.models.loader  # noqa: F401
        return True
    except Exception as e:
        if os.environ.get("RL_REQUIRE_BHASKERA"):          # set on Param Rudra: the course requires Bhaskera
            raise RuntimeError(f"Bhaskera cannot be imported ({e!r}); refusing to fall back to plain "
                               "transformers on Rudra (unset RL_REQUIRE_BHASKERA to allow it)") from e
        return False


def _bhaskera_cfg(lora: bool, qlora: bool, dtype: torch.dtype, r: int, alpha: int, targets: list, lr: float = 1e-5):
    from bhaskera.config import Config
    return Config.from_dict({
        "model": {"name": str(config.HF_DIR), "dtype": {torch.bfloat16: "bfloat16", torch.float32: "float32",
                                                        torch.float16: "float16"}[dtype],
                  "attn_impl": "sdpa", "use_liger_kernel": False, "fused_linear_ce": False,
                  "quantization": "qlora" if qlora else "none"},
        "lora": {"enabled": lora, "r": r, "alpha": alpha, "dropout": 0.0, "target_modules": list(targets)},
        "training": {"lr": lr, "weight_decay": 0.0, "distributed": {"strategy": "ddp"},
                     "optimizer": {"backend": "default", "kwargs": {"betas": [0.9, 0.99], "weight_decay": 0.0}}},
    })


def _adapter_fits(adapter: str) -> bool:
    """False only when the adapter's config names a different base model folder than the one in use."""
    f = Path(adapter) / "adapter_config.json"
    if not f.exists():
        return True
    base = json.loads(f.read_text()).get("base_model_name_or_path")
    if not base:
        return True
    try:
        return Path(base).resolve() == Path(config.HF_DIR).resolve()
    except OSError:
        return True


def build_policy(device: str, dtype: torch.dtype, *, trainable: bool, init_adapter: str | None = None,
                 qlora: bool = False, r: int = config.LORA["r"], alpha: int = config.LORA["alpha"],
                 targets: list = config.LORA["targets"], backend: str = "auto"):
    """Returns (model, info).  trainable=False gives an eval-mode model (prepass, C5)."""
    if init_adapter and config.TINY and not (Path(init_adapter) / "adapter_config.json").exists():
        # smoke test on the laptop before the GPU job: the adapter of the previous round is trained on the GPU and
        # need not be here; a fresh LoRA of the configured shape stands in (the code path is tested, not the weights)
        print(f"smoke test: {init_adapter} is not here; a fresh LoRA (r={r}, alpha={alpha}) stands in on the tiny "
              "model", flush=True)
        init_adapter, trainable_lora = None, True
    elif init_adapter and config.TINY and not _adapter_fits(init_adapter):
        # smoke test of a later round: the real adapter belongs to the 1B/3B model and cannot load onto the tiny
        # one, so a fresh LoRA of the same shape stands in (the code path is tested, not the weights)
        ac = json.loads((Path(init_adapter) / "adapter_config.json").read_text())
        print(f"smoke test: {init_adapter} is for {ac.get('base_model_name_or_path')}; a fresh LoRA "
              f"(r={ac['r']}, alpha={ac['lora_alpha']}) stands in on the tiny model", flush=True)
        r, alpha, targets = ac["r"], ac["lora_alpha"], sorted(ac["target_modules"])
        init_adapter, trainable_lora = None, True
    else:
        trainable_lora = trainable
    use_bh = backend == "bhaskera" or (backend == "auto" and bhaskera_available())
    new_lora = trainable_lora and not init_adapter
    info = {"backend": "bhaskera" if use_bh else "hf", "qlora": qlora, "attn_impl": "sdpa"}
    if use_bh:
        from bhaskera.models.loader import build_model
        cfg = _bhaskera_cfg(new_lora, qlora, dtype, r, alpha, targets)
        dev = torch.device(device if device != "cuda" else "cuda:0")
        model, profile = build_model(cfg, dev)
        info.update({"bhaskera_detected_lora_targets": list(profile.lora_targets or []),
                     "decoder_layer": getattr(profile.decoder_layer_cls, "__name__", str(profile.decoder_layer_cls)),
                     "is_moe": profile.is_moe})
        info["_bhaskera_cfg"] = cfg
    else:
        from transformers import AutoModelForCausalLM
        kw = {"torch_dtype": dtype, "attn_implementation": "sdpa"}
        if qlora:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
            kw["device_map"] = {"": 0 if device == "cuda" else "cpu"}
        model = AutoModelForCausalLM.from_pretrained(config.HF_DIR, **kw)
        if not qlora:
            model = model.to(device)
        if new_lora:
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(targets),
                                                     bias="none", task_type="CAUSAL_LM"))
    if init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
    info["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["lora_modules"] = sorted({n.split(".lora_")[0].split(".")[-1] for n, p in model.named_parameters()
                                   if ".lora_" in n})
    info["lora_param_dtype"] = str(next((p.dtype for n, p in model.named_parameters() if ".lora_A" in n), None))
    return model, info


def build_optimizer(model, info: dict, lr: float):
    """Bhaskera's AdamW (fused on GPU) when the model came from Bhaskera, plain AdamW otherwise."""
    params = [p for p in model.parameters() if p.requires_grad]
    if info.get("backend") == "bhaskera":
        from bhaskera.trainer.optim import build_optimizer as bh_opt
        cfg = info["_bhaskera_cfg"]
        cfg.training.lr = lr
        opt = bh_opt(model, cfg.training)
        info["optimizer"] = "bhaskera.trainer.optim AdamW (betas 0.9/0.99, wd 0, fused on GPU)"
        return opt, params
    info["optimizer"] = "torch AdamW (betas 0.9/0.99, wd 0)"
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99)), params
