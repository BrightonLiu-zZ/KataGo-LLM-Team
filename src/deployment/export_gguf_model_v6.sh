#!/usr/bin/env bash
# Merged v6b model -> Q4_K_M GGUF for LM Studio / llama.cpp. CPU only.
#
#   python src/model_training/merge_sft_v6.py        # once: LoRA -> merged weights
#   bash src/deployment/export_gguf_model_v6.sh
#
# Differences from export_gguf_model_v4.sh:
#   * it never deletes ./llama.cpp; an existing build is reused;
#   * the chat template stored in the GGUF always opens the assistant turn with
#     the empty <think></think> block. The model was trained that way
#     (enable_thinking=False, ADR 0003), and baking it in means the server needs
#     no thinking setting and the prompt needs no "/no_think".
set -euo pipefail

cd "$(dirname "$0")/../.."
MERGED_MODEL_DIR=${MERGED_MODEL_DIR:-runs/Qwen3-8B-SFT-Go-v6b-merged}
NAME=${NAME:-qwen3-8b-go-v6b}
QUANT_METHOD=${QUANT_METHOD:-Q4_K_M}
OUT_DIR=${OUT_DIR:-.}
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-llama.cpp}
IMAGE=${IMAGE:-katago-llm}
THREADS=${THREADS:-16}
KEEP_F16=${KEEP_F16:-0}

F16="$OUT_DIR/$NAME-f16.gguf"
QUANT="$OUT_DIR/$NAME-$QUANT_METHOD.gguf"
QUANTIZE="$LLAMA_CPP_DIR/build/bin/llama-quantize"

[[ -f "$MERGED_MODEL_DIR/config.json" ]] || {
    echo "no merged model in $MERGED_MODEL_DIR; run src/model_training/merge_sft_v6.py" >&2; exit 2; }
[[ -e "$QUANT" ]] && { echo "$QUANT already exists; move it away first" >&2; exit 2; }

if [[ ! -x "$QUANTIZE" ]]; then
    [[ -d "$LLAMA_CPP_DIR" ]] || git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
    cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build"
    cmake --build "$LLAMA_CPP_DIR/build" --config Release -j "$THREADS"
fi

# Staging copy: same weights (symlinked), patched chat template.
STAGE=$(mktemp -d "$OUT_DIR/.gguf-stage.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
for f in "$MERGED_MODEL_DIR"/*; do
    case "$(basename "$f")" in
        chat_template.jinja) ;;
        *.safetensors) ln -s "$(realpath --relative-to="$STAGE" "$f")" "$STAGE/" ;;
        *) cp "$f" "$STAGE/" ;;
    esac
done
python3 - "$MERGED_MODEL_DIR/chat_template.jinja" "$STAGE/chat_template.jinja" <<'PY'
import sys
src, dst = sys.argv[1:]
text = open(src, encoding="utf-8").read()
old = "{%- if enable_thinking is defined and enable_thinking is false %}"
if text.count(old) != 1:
    sys.exit("chat template changed: the enable_thinking switch was not found exactly once")
open(dst, "w", encoding="utf-8").write(text.replace(old, "{%- if true %}"))
PY
chmod -R a+rX "$STAGE"

echo "[1/2] $MERGED_MODEL_DIR -> $F16"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= \
    -v "$PWD:/workspace" -w /workspace "$IMAGE" \
    python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$STAGE" --outtype f16 --outfile "$F16" \
    --model-name "$NAME"

echo "[2/2] $F16 -> $QUANT"
LD_LIBRARY_PATH="$LLAMA_CPP_DIR/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$QUANTIZE" "$F16" "$QUANT" "$QUANT_METHOD" "$THREADS"
[[ "$KEEP_F16" == 1 ]] || rm -f "$F16"
ls -la "$QUANT"
