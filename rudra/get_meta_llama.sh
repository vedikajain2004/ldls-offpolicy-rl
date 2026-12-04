#!/usr/bin/env bash
# Download the official meta-llama/Llama-3.2-{1B,3B}-Instruct (gated) next to the mirror the runs used, so that
# scripts/compare_checkpoints.py can show they are the same model. Run it yourself, once per model, on the
# login node (the course guide downloads models on the login node too):
#
#     cd /scratch/ldls-iiitd/ldls2026/group_1/rl-final && git pull && bash rudra/get_meta_llama.sh 3b
#     (1B: bash rudra/get_meta_llama.sh, or ... 1b)
#
# Token: a fine-grained Hugging Face token with only "Read access to contents of all public gated repos you
# can access" is enough. It is read without echo, passed to the official download through the environment,
# and never written to a file or to the shell history. The account is shared by the whole class, so delete the
# token on huggingface.co (Settings -> Access Tokens) as soon as the download has finished.
#
# 3B: the mirror's weights were deleted after the 3B runs, so this also records Hugging Face's file listing
# (sha256 of every weight file) of the official repo and of the mirror at the revision the runs used, and fetches
# the mirror's small files (configs, tokenizer). Only if the weight hashes differ does it fetch the mirror's
# weights too (6.4 GB, no token needed) for a tensor-by-tensor comparison. Nothing here computes anything large:
# the comparison itself is a CPU job (it prints the command at the end).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source rudra/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=0           # env.sh silences them for job logs; here they show the download
SIZE="${1:-1b}"
case "$SIZE" in
  1b) NAME=Llama-3.2-1B-Instruct; GB=2.5
      REV=9213176726f574b556790deb65791e0c5aa438b6   # meta-llama main on 4 Dec 2026 (files last changed 24 Oct 2024)
      MIRROR_REV=5a8abab4a5d6f164389b1079fb721cfab8d7126c ;;
  3b) NAME=Llama-3.2-3B-Instruct; GB=6.4
      REV=main                                       # resolved to the commit and recorded in REVISION
      MIRROR_REV=006f5dcd1393c3add266de40994ba96225e9689d ;;
  *)  echo "usage: bash rudra/get_meta_llama.sh [1b|3b]" >&2; exit 2 ;;
esac
OUT=models/hf/meta-llama-$NAME
USED=models/hf/$NAME
if [ -f "$OUT/REVISION" ]; then
  echo "already downloaded: $OUT"
else
  read -rsp "Hugging Face token (not echoed, not stored; paste, then Enter): " tok; echo
  echo "downloading meta-llama/$NAME (about $GB GB; an interrupted download resumes when you run this again)"
  HF_TOKEN="$tok" "$RL_PY" scripts/get_model.py --repo "meta-llama/$NAME" --revision "$REV" --out "$OUT" \
      --hashes-out "$OUT/HF_FILES.json" \
    || { unset tok; echo "download failed (token without access to the gated repo?)" >&2; exit 1; }
  unset tok
  rm -rf "$OUT/original"                         # Meta's own-format duplicate of the weights, if fetched
fi
if [ "$SIZE" = 3b ]; then
  # the mirror at the revision the runs used: its file listing and its small files (no token)
  env -u HF_TOKEN "$RL_PY" scripts/get_model.py --repo "unsloth/$NAME" --revision "$MIRROR_REV" \
      --hashes-out "$OUT/MIRROR_FILES.json" --hashes-only
  if ! ls "$USED"/*.safetensors >/dev/null 2>&1; then
    if "$RL_PY" - "$OUT/HF_FILES.json" "$OUT/MIRROR_FILES.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["files"] for p in sys.argv[1:3])
w = lambda d: {k: v.get("sha256") for k, v in d.items() if k.endswith(".safetensors")}
print("weight files:", sorted(w(a)), "official;", sorted(w(b)), "mirror")
sys.exit(0 if w(a) == w(b) else 1)
PY
    then
      echo "the mirror's weight files have the same sha256 as the official ones: fetching only its small files"
      env -u HF_TOKEN "$RL_PY" scripts/get_model.py --repo "unsloth/$NAME" --revision "$MIRROR_REV" --out "$USED" --no-weights
    else
      echo "the weight files differ: fetching the mirror's weights ($GB GB) for a tensor-by-tensor comparison"
      env -u HF_TOKEN "$RL_PY" scripts/get_model.py --repo "unsloth/$NAME" --revision "$MIRROR_REV" --out "$USED"
    fi
  fi
fi
rm -rf "$HF_HOME" "$OUT/.cache" "$USED/.cache"   # nothing else of the downloads is kept
ls -la "$OUT"
echo "Done. Delete the token on huggingface.co now. The comparison is a CPU job:"
if [ "$SIZE" = 3b ]; then
  echo "  python slurm/submit.py --cpu provenance3b --time 00:05:00 -- env RL_MODEL=3b python scripts/compare_checkpoints.py"
else
  echo "  python slurm/submit.py --cpu provenance --time 00:05:00 -- python scripts/compare_checkpoints.py"
fi
