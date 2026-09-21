#!/usr/bin/env bash
# Upload a LoRA checkpoint to HuggingFace `brightonliuzZ/grpo-go-checkpoints`.
#
#   bash src/model_training/upload_checkpoint.sh runs/Qwen3-8B-SFT-Go-v6a v6a
#   bash src/model_training/upload_checkpoint.sh runs/Qwen3-8B-SFT-Go-v6a/checkpoint-5000 v6a/checkpoint-5000
#
# Why this exists as a script: v4's checkpoint-3000 was the best model the
# project had and existed only on this server when the workspace was wiped
# (docs/RECOVERY-2026-05-06.md). Every new best checkpoint goes up the day it
# is produced.
#
# Server gotchas encoded here (CLAUDE.md, "HuggingFace upload gotchas"):
#   * --repo-type=model is mandatory;
#   * `hf upload-large-folder` writes metadata INTO the source folder, which
#     fails on Docker-created (root-owned) run directories — so plain
#     `hf upload` is used;
#   * the xet cache under ~/.cache/huggingface may be root-owned, so
#     HF_XET_CACHE is redirected.
set -euo pipefail

SRC="${1:?usage: upload_checkpoint.sh <local-dir> <path-in-repo>}"
DEST="${2:?usage: upload_checkpoint.sh <local-dir> <path-in-repo>}"
REPO="${REPO:-brightonliuzZ/grpo-go-checkpoints}"

[[ -d "$SRC" ]] || { echo "no such directory: $SRC" >&2; exit 2; }

# Trainers run as root inside the container and save checkpoints with mode 600,
# so the host user cannot even read them (CLAUDE.md, "File permission issue").
# Make the tree readable from inside the container before uploading.
if [[ ! -r "$SRC/adapter_model.safetensors" && ! -r "$SRC/config.json" ]]; then
    echo "[upload] $SRC is not readable by $(id -un); fixing modes via ${CONTAINER:-exp05}"
    docker exec "${CONTAINER:-exp05}" bash -lc "chmod -R a+rX /workspace/${SRC#./}" \
        || { echo "could not make $SRC readable" >&2; exit 2; }
fi

export HF_XET_CACHE="${HF_XET_CACHE:-$HOME/xet_cache_new}"
mkdir -p "$HF_XET_CACHE"

# A run directory also holds intermediate checkpoints, each carrying optimizer
# and scheduler state: 14 GB for a run whose adapter is 1.4 GB. `hf upload
# --exclude` did not reliably drop them (it removed one file of 41), so the
# files to publish are staged into a temporary directory instead — what gets
# uploaded is then exactly what is listed here. Set WHOLE_TREE=1 to upload the
# run directory as it stands, checkpoints included.
UPLOAD_DIR="$SRC"
STAGE=""
if [[ -z "${WHOLE_TREE:-}" && -e "$SRC/adapter_model.safetensors" ]]; then
    STAGE="$(mktemp -d)"
    trap 'rm -rf "$STAGE"' EXIT
    for f in adapter_config.json adapter_model.safetensors chat_template.jinja \
             tokenizer.json tokenizer_config.json special_tokens_map.json \
             added_tokens.json vocab.json merges.txt README.md training_args.bin; do
        [[ -e "$SRC/$f" ]] && cp "$SRC/$f" "$STAGE/"
    done
    UPLOAD_DIR="$STAGE"
fi

echo "uploading $UPLOAD_DIR -> $REPO/$DEST ($(du -sh "$UPLOAD_DIR" | cut -f1))"
hf upload "$REPO" "$UPLOAD_DIR" "$DEST" --repo-type=model
echo "done: https://huggingface.co/$REPO/tree/main/$DEST"
