# Playing against the model

Everything runs on one Windows PC: a Go board program (Lizzie), a small C++
program that translates (the GTP proxy), and a local model server (LM Studio).

```text
Lizzie  <-- GTP -->  gtp_proxy_v6  <-- HTTP, port 1234 -->  LM Studio + GGUF model
```

KataGo is not involved during play. It was used only to label the training data.

## Setup

You need Windows, an NVIDIA GPU with 8 GB of VRAM,
[LM Studio](https://lmstudio.ai/) and
[Lizzie](https://github.com/featurecat/lizzie/releases).

1. Download `qwen3-8b-go-v6b-Q4_K_M.gguf` (about 5 GB) from
   [brightonliuzZ/qwen3-8b-go-v6b](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v6b).
2. Load it in LM Studio and start the local server on port 1234.
3. Build the proxy in the *Developer Command Prompt for Visual Studio*:
   ```bat
   cd src\interception
   cl.exe /std:c++17 /EHsc /utf-8 /W4 /O2 gtp_proxy_v6.cpp /Fe:gtp_proxy_v6.exe /link ws2_32.lib
   ```
4. In Lizzie, set the engine to the absolute path of `gtp_proxy_v6.exe`.
5. Set the board to 9x9 and play. The model's `GROUPS`, `THREATS`, `CANDIDATES`
   and `PLAN` lines appear in Lizzie's GTP console.

If LM Studio reports an unknown model, copy the name it shows and pass it to the
proxy: `gtp_proxy_v6.exe --model NAME`. `--host` and `--port` work the same way.

`llama-server` from llama.cpp works in place of LM Studio:

```bash
llama-server -m qwen3-8b-go-v6b-Q4_K_M.gguf --port 1234 -c 2048
```

## What the proxy does

- **It keeps its own board.** GTP reports each stone played but never the stones
  captured, so the proxy resolves captures and ko itself
  ([ADR 0004](adr/0004-cpp-gtp-proxy-with-own-board-state.md)).
- **It rebuilds the training prompt.** Board drawing, last eight moves, side to
  move, and the list of legal moves.
  [`test_gtp_proxy_v6.py`](../src/interception/test_gtp_proxy_v6.py) checks that the
  text is byte-identical to the Python code that built the training data.
- **It never plays an illegal move.** If the model names one, gives no readable move,
  or the server does not answer, the proxy passes and says why in the console.

## How the 4-bit model was checked

The results in the README were measured on the full-precision weights. The 4-bit file
was compared with them on 60 test positions. Both gave a legal move every time and the
same move 48 times. The 4-bit file picked KataGo's first choice 21 times, the original
23 times. It also finished four full games through this proxy, two against the
random bot (both won) and two against GNU Go level 1 (both lost), with no illegal
moves. That is enough to show it works, not to measure its strength.

## Building the GGUF yourself

```bash
python src/model_training/merge_sft_v6.py       # LoRA adapter -> merged weights
bash src/deployment/export_gguf_model_v6.sh     # merged weights -> Q4_K_M GGUF, CPU only
```

The GGUF carries a chat template with Qwen3's thinking mode switched off, because
the model was trained that way.

## Older models

| Model | GGUF | Proxy source | Windows build |
|---|---|---|---|
| v4 | [qwen3-8b-go-v4](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v4) | `gtp_proxy_v4.cpp` | [Release v2.0.0](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/releases/tag/v2.0.0) |
| Untuned Qwen3-8B | [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `gtp_proxy_v4_base.cpp` | build from source |
| v1 (Qwen2.5-7B) | [qwen2.5-7b-go](https://huggingface.co/brightonliuzZ/qwen2.5-7b-go) | `gtp_proxy.cpp` | [Release v1.0.0](https://github.com/BrightonLiu-zZ/KataGo-LLM-Team/releases/tag/v1.0.0) |

Setup and troubleshooting for these are in
[GTP_PROXY_GUIDE.md](../src/interception/GTP_PROXY_GUIDE.md). Each proxy matches
the prompt of its own model, so do not mix them.
