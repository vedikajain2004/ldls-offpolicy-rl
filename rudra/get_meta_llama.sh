#!/usr/bin/env bash
# Download the official meta-llama/Llama-3.2-1B-Instruct (gated) next to the mirror the runs used, so that
# scripts/compare_checkpoints.py can show they are the same model. Run it yourself, once, on the login node
# (the course guide downloads models on the login node too):
#
#     cd /scratch/ldls-iiitd/ldls2026/group_1/rl-final && git pull && bash rudra/get_meta_llama.sh
#
# Token: a fine-grained Hugging Face token with only "Read access to contents of all public gated repos you
# can access" is enough. It is read without echo, passed to this one download through the environment, and
# never written to a file or to the shell history. The account is shared by the whole class, so delete the
# token on huggingface.co (Settings -> Access Tokens) as soon as the download has finished.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source rudra/env.sh
OUT=models/hf/meta-llama-Llama-3.2-1B-Instruct
REV=9213176726f574b556790deb65791e0c5aa438b6     # meta-llama main on 4 Dec 2026 (files last changed 24 Oct 2024)
if [ -f "$OUT/REVISION" ]; then echo "already downloaded: $OUT"; exit 0; fi
read -rsp "Hugging Face token (not echoed, not stored): " tok; echo
HF_TOKEN="$tok" "$RL_PY" scripts/get_model.py --repo meta-llama/Llama-3.2-1B-Instruct --revision "$REV" --out "$OUT" \
  || { unset tok; echo "download failed (token without access to the gated repo?)" >&2; exit 1; }
unset tok
rm -rf "$HF_HOME"                                # nothing else of the download is kept
rm -rf "$OUT/original"                           # Meta's own-format duplicate of the weights, if fetched
ls -la "$OUT"
echo "Done. Delete the token on huggingface.co now. The comparison runs as a CPU job (scripts/compare_checkpoints.py)."
