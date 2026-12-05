#!/usr/bin/env bash
# Meta's Llama-3.2-3B-Instruct for the 3B bonus (gated: needs your Hugging Face token), at the revision the
# earlier 3B runs recorded (BUILD_INFO-Llama-3.2-3B-Instruct.json), into models/hf/Llama-3.2-3B-Instruct.
# On the laptop it also fetches the 1B weights (Meta, the revision Rudra uses) if they are not there yet.
# Run it yourself, once on each machine:
#     Rudra (login node):  cd /scratch/ldls-iiitd/ldls2026/group_1/rl-final && git pull && bash rudra/get_3b.sh
#     laptop (WSL):        bash ~/ldls-laptop/rl-final/rudra/get_3b.sh
# The token is read without echo and passed to the download only through the environment; it is never written
# anywhere. Delete it on huggingface.co (Settings -> Access Tokens) when both downloads have finished.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ -d /scratch/ldls-iiitd ]; then
  source rudra/env.sh; PYB="$RL_PY"; export HF_HUB_DISABLE_PROGRESS_BARS=0; ON=rudra
else
  PYB="${HOME}/ldls-laptop/venv/bin/python"; ON=laptop
fi
WANT="Llama-3.2-3B-Instruct:0cb88a4f764b7a12671c53f0838cd831a0843b95"
[ "$ON" = laptop ] && WANT="Llama-3.2-1B-Instruct:9213176726f574b556790deb65791e0c5aa438b6 $WANT"
todo=""
for w in $WANT; do [ -f "models/hf/${w%%:*}/.complete" ] || todo="$todo $w"; done
if [ -z "$todo" ]; then echo "already there:$WANT"; exit 0; fi
read -rsp "Hugging Face token (not echoed, not stored; paste, then Enter): " tok; echo
for w in $todo; do
  NAME=${w%%:*}; REV=${w##*:}; OUT=models/hf/$NAME
  echo "downloading meta-llama/$NAME at $REV on the $ON"
  HF_TOKEN="$tok" "$PYB" scripts/get_model.py --repo "meta-llama/$NAME" --revision "$REV" --out "$OUT" \
      --hashes-out "$OUT/HF_FILES.json" || { unset tok; echo "download failed (token without access?)" >&2; exit 1; }
  rm -rf "$OUT/original" "$OUT/.cache"
  if [ "$ON" = laptop ]; then "$PYB" rudra/laptop/check_hf.py "$OUT"; fi   # no hashing on Rudra's login node
  date -Iseconds > "$OUT/.complete"
  du -sh "$OUT"
done
unset tok
[ "$ON" = rudra ] && rm -rf "$HF_HOME"
echo "Done on the $ON. (Delete the token on huggingface.co once both machines have it.)"
