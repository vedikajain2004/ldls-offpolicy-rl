# Environment for every job on Param Rudra (CPU and GPU) and for slurm/submit.py's smoke test.
# rudra/env.sh does the work: the shared Bhaskera environment (read-only), all caches inside the team folder.  Here we only check that the environment is usable and log what it is.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/rudra/env.sh"
if [ ! -x "$RL_PY" ]; then
  echo "[env] the shared Python environment $RL_PYENV is missing (see README: R6, if master/ changes)" >&2
  return 1 2>/dev/null || exit 1
fi
"$RL_PY" - <<'EOF' >&2 || { echo "[env] the shared environment cannot import what we need" >&2; return 1 2>/dev/null || exit 1; }
import importlib, sys
v = {m: getattr(importlib.import_module(m), "__version__", "?") for m in ("torch", "transformers", "peft", "accelerate")}
import bhaskera.models.loader  # noqa: F401  (the course requires Bhaskera)
try:
    v["bitsandbytes"] = importlib.import_module("bitsandbytes").__version__   # only the 3B QLoRA bonus needs it
except Exception:
    v["bitsandbytes"] = "absent"
print(f"[env] python {sys.version.split()[0]}, " + ", ".join(f"{k} {x}" for k, x in v.items()) + ", bhaskera ok")
EOF
export HF_HUB_OFFLINE=1                # jobs use the checkpoint in models/, never download (bootstrap excepted)
