# Source me on Param Rudra (login node and every job):   source rudra/env.sh
#
# Course rules: write nothing outside /scratch/ldls-iiitd/ldls2026/<team folder>, keep only what a run needs,
# use Bhaskera.  The cluster cannot reach PyPI, and the account is shared by the whole class, so:
#   * Python: the course's shared Bhaskera environment (master/env, set up by master/env.sh: Python 3.12,
#     torch 2.6, transformers 5.11, peft 0.22, accelerate 1.16, Bhaskera) is used read-only; nothing is
#     installed. Until 3 Dec it was master/Bhaskera/.venv-bhaskera (Python 3.11, torch 2.5.1, transformers
#     5.12.1, no peft/accelerate, which this repo then vendored); see README R6.
#   * Every cache and temporary file of every tool goes to <team folder>/cache (jobs use a per-job folder
#     that is deleted when the job ends); `bash rudra/cleanup.sh` removes what is no longer needed.
# Layout:  group_1/rl-final/  this repo (git clone from GitHub) + models/ data/ runs/ results/ (from runs)
#          group_1/cache/     caches and temporary files only
_rl_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RL_REPO="$_rl_repo"
export RL_GROUP_DIR="${RL_GROUP_DIR:-$(dirname "$_rl_repo")}"
case "$RL_GROUP_DIR" in
  /scratch/ldls-iiitd/ldls2026/?*) ;;
  *) [ -n "${RL_ALLOW_ANY_DIR:-}" ] || echo "[rudra/env] WARNING: $RL_GROUP_DIR is not a team folder under /scratch/ldls-iiitd/ldls2026" >&2 ;;
esac
export RL_CACHE="$RL_GROUP_DIR/cache"
mkdir -p "$RL_CACHE/tmp"

# --- Python: the shared Bhaskera environment (override for tests: RL_PYENV). This does what master/env.sh
# does (PATH, CUDA_HOME, quiet logs) without sourcing it: that script points every cache into master/cache
# and creates folders there, and we write nothing outside the team folder.
_rl_master=/scratch/ldls-iiitd/ldls2026/master
export RL_PYENV="${RL_PYENV:-$_rl_master/env}"
[ -d /usr/local/cuda-12.4 ] && export CUDA_HOME=/usr/local/cuda-12.4
export RAY_DATA_DISABLE_PROGRESS_BARS=1 GRPC_VERBOSITY=ERROR GLOG_minloglevel=2 PYTHONWARNINGS=ignore::DeprecationWarning
export RL_PY="$RL_PYENV/bin/python"
export PATH="$RL_PYENV/bin:$PATH"
export PYTHONPATH="$RL_REPO${RL_PYTHONPATH_EXTRA:+:$RL_PYTHONPATH_EXTRA}"
# compiled extras that cannot come through git (bitsandbytes for the 3B QLoRA bonus), unpacked from their
# official wheels into the team cache; deleted with it
[ -d "$RL_CACHE/pyextra" ] && export PYTHONPATH="$PYTHONPATH:$RL_CACHE/pyextra"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export RL_REQUIRE_BHASKERA=1                     # never silently fall back to plain transformers

# --- every cache / temp file inside the team folder (the shared account's ~/.bashrc points elsewhere)
export XDG_CACHE_HOME="$RL_CACHE/xdg-cache" XDG_CONFIG_HOME="$RL_CACHE/xdg-config"
export XDG_DATA_HOME="$RL_CACHE/xdg-data" XDG_STATE_HOME="$RL_CACHE/xdg-state"
export TMPDIR="$RL_CACHE/tmp" TMP="$RL_CACHE/tmp" TEMP="$RL_CACHE/tmp"
export HISTFILE="$RL_CACHE/bash_history" LESSHISTFILE=- PYTHON_HISTORY="$RL_CACHE/python_history"
export UV_CACHE_DIR="$RL_CACHE/uv" PIP_CACHE_DIR="$RL_CACHE/pip" PIP_NO_CACHE_DIR=1
export HF_HOME="$RL_CACHE/hf" HUGGINGFACE_HUB_CACHE="$RL_CACHE/hf/hub" HF_HUB_CACHE="$RL_CACHE/hf/hub" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_DATASETS_CACHE="$RL_CACHE/hf/datasets"
export TRITON_CACHE_DIR="$RL_CACHE/triton" TRITON_HOME="$RL_CACHE/triton-home" TORCH_HOME="$RL_CACHE/torch"
export TORCHINDUCTOR_CACHE_DIR="$RL_CACHE/inductor" TORCH_EXTENSIONS_DIR="$RL_CACHE/torch-ext"
export CUDA_CACHE_PATH="$RL_CACHE/nv" MPLCONFIGDIR="$RL_CACHE/mpl" NUMBA_CACHE_DIR="$RL_CACHE/numba"
export WANDB_MODE=disabled WANDB_DIR="$RL_CACHE/wandb" WANDB_CACHE_DIR="$RL_CACHE/wandb" WANDB_DATA_DIR="$RL_CACHE/wandb"
export WANDB_CONFIG_DIR="$RL_CACHE/wandb" RAY_TMPDIR="$RL_CACHE/tmp" TUNE_RESULT_DIR="$RL_CACHE/ray"
export RAY_AIR_LOCAL_CACHE_DIR="$RL_CACHE/ray" CCACHE_DIR="$RL_CACHE/ccache"
export SPACK_USER_CONFIG_PATH="$RL_CACHE/spack-config" SPACK_USER_CACHE_PATH="$RL_CACHE/spack-cache"
export TOKENIZERS_PARALLELISM=false
[ -n "${SLURM_CPUS_PER_TASK:-}" ] && export RL_THREADS="${RL_THREADS:-$SLURM_CPUS_PER_TASK}"
unset _rl_repo _rl_master
