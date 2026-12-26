# CLAUDE.md — KataGo LLM workspace

Single source of truth for this repo. Prefer this over stale comments in random files.

**Companion docs:**

- [`CONTEXT.md`](./CONTEXT.md) — glossary. What the project's terms mean, and which
  synonyms to avoid. Read it before naming anything new.
- [`docs/adr/`](./docs/adr/) — why the hard-to-reverse decisions were made the way
  they were.
- [`docs/RECOVERY-2026-05-06.md`](./docs/RECOVERY-2026-05-06.md) — the 2026-05-06
  data-loss incident: what was lost permanently, what was rebuilt and how.

---

## What this repo is

- **Goal:** Train LLMs to play **9×9 Go** and state what they see on the board, using **KataGo** as the teacher. v1–v5 trained with **GRPO** only; v6 trains by **SFT** first (rules, then KataGo's moves), and that is what worked.
- **Current state:** the v6 generation is complete and no experiment is running. The release model is **exp06b** (`v6b`, Qwen3-8B + LoRA r=128, `train_sft_v6.py`); the GRPO stage after it (exp06c, `train_grpo_v6.py`) added nothing measurable. See ADR 0007 and its Amendment 1.
- **Experiment ↔ W&B mapping and the exp04 post-mortem:** `notebooks/exp01-04_analysis.ipynb` (executed; data cached in `notebooks/data/`).
- **Edge deployment:** GGUF Q4_K_M → **LM Studio** → **C++ GTP proxy** → **Lizzie** (Go GUI). v6b uses `export_gguf_model_v6.sh` + `gtp_proxy_v6.cpp`; v4 and the **un-fine-tuned base model** have their own proxies. User-facing guide: `docs/DEPLOYMENT.md`.
- **Legacy:** `train_grpo_v3.py` (v3 dataset), `train_grpo.py` (Qwen2.5-7B v1).

---

## Git conventions

- **Committing and pushing is governed by the `commit-and-push` skill**
  (`.claude/skills/commit-and-push/SKILL.md` — deliberately **not** in version
  control, since `.claude/` is gitignored; recreate it on a new machine) — it
  is the authority on batching
  (one commit per file), message style (**no `feat:`/`chore:` prefixes**), what
  may be touched (only files already changed in `git status`), and the push
  flow (commit everything, push once at the end). Follow it whenever asked to
  commit, push, or land the current changes.
- **Never add `Co-Authored-By: Claude` (or any AI attribution) to commit messages.** Commits are authored solely by the human developer.
- Run commands from **repository root** unless a script says otherwise.
- **Board:** columns **A–J** (skip **I**), rows **1–9** (1 = bottom). Moves: `C4`, `PASS`.
- Keep **`VALID_COLS = set("ABCDEFGHJ")`** consistent everywhere it appears.
- **Qwen3 chat:** always use **`enable_thinking=False`** in `apply_chat_template()` for training and interactive tests — native thinking mode blows the token budget before `MOVE:`.

---

## Environment

**Docker (recommended):**
```bash
# Production (RTX Ada, vLLM, Flash Attention 2)
docker build -f Dockerfile -t katago-llm .
docker run --gpus all -it -v $(pwd):/workspace -w /workspace katago-llm bash

# Local dev (4-bit quant, no vLLM)
docker build -f Dockerfile.local -t katago-llm-local .
docker run --gpus all -it -v $(pwd):/workspace -w /workspace katago-llm-local bash
```

**Conda (manual):**
```bash
conda create -n katago-llm python=3.10 -y && conda activate katago-llm
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets accelerate peft trl bitsandbytes pandas scipy wandb sgfmill
```

**KataGo:** binary `KataGo_engine/katago` (`chmod +x`), weights `KataGo_engine/KataGo18b9x9.gz`. Paths in `src/data_acquiring/get_topk_from_katago/run_katago_analysis.py`.

The binary is CUDA-linked and needs `libcublas.so.12` + `libcudnn.so.9`, which the
bare host does not have — running it directly fails with a shared-library error.
It has always been run inside the CUDA container. Rebuild that image from
`Dockerfile` if it is missing. The weights currently in place are
`kata1-b18c384nbt-s9996604416-d4316597426` re-downloaded from katagotraining.org;
the original net file was lost and its exact identity is unknown, so KataGo evals
generated from here on will not be bit-identical to the v3 corpus.

---

## Data pipeline (v3 JSONL → v4 training set)

Typical v3 flow (each step feeds the next; edit paths in scripts as needed):

1. `filter_9x9.py` → filtered SGFs
2. `sgf_to_jsonl.py` → `data/json_output.jsonl`
3. `run_katago_analysis.py` → enriched JSONL with KataGo evals
4. `prepare_training_data.py` (v3) → e.g. `data/training_ready_data_v3.jsonl`
5. `data_quality_cut.py` → `data/training_data_quality_filtered_v3.jsonl`
6. `data_augmentation.py` → `data/training_data_augmented_v3.jsonl` (D4 × color)
7. Shuffle → `data/training_data_augmented_shuffled_v3.jsonl`

**v4 dataset (do not re-augment):** from the **already augmented** shuffled v3 file, run:

```bash
python src/data_acquiring/get_train_ready_data/prepare_v4_dataset.py
```

This builds **`data/training_data_v4.jsonl`**: restores **valid empty coordinates** in each prompt (stripped by augmentation), **downsamples lopsided** positions (root winrate above 0.95 or below 0.05) to **30%**, keeps balanced positions fully, then shuffles (113,404 rows).

**Where the chain is broken.** Steps 1–4 cannot be re-run against the original
corpus: `data/json_output_with_topk_official.jsonl` (18,493 positions, ~48
GPU-hours of KataGo analysis) and `data/training_ready_data_v3.jsonl` were
destroyed on 2026-05-06 and exist nowhere. The pipeline is intact from step 6
onward because `training_data_augmented_v3.jsonl` had been archived to HF.

Step 5's output was rebuilt by inverting step 6 — the augmenter tags identity
records with `_aug0`, so they can be selected and un-suffixed:

```bash
python src/data_acquiring/get_train_ready_data/reconstruct_quality_filtered_from_augmented.py
```

Yields 16,875 records, matching the original count exactly. To rebuild the corpus
from scratch you need the source SGFs (last known location: a Windows machine,
`D:\katago_old\9x9_online_go_game`) and a full re-run of steps 1–4.

---

## Training

**Active — v6 (exp06a → exp06b → exp06c, complete)**

**Why the generation exists:** exp05c raised the held-out core reward 0.485 →
0.522 while its KataGo top-1 agreement stayed at 4.6 %, it could not count
liberties (11 % = chance), never named a capturing move (0 %), and called
occupied points legal. GRPO cannot install rules the base model cannot already
execute. v6 teaches the rules by SFT first, then lets GRPO train the play.
Rationale: `docs/adr/0007-sft-first-v6-rules-then-play-then-grpo.md`; every
number behind it: `docs/EXP06-EVIDENCE.md`; full config snapshot:
`config/exp06.yaml`.

**How it turned out: the SFT half worked, the GRPO half did not.** exp06b is
the release model — it plays **1.000 vs the random bot with 0 illegal moves in
50 games** (v5c: 0.560 with 45 illegal) and is the first model in the project
to beat GnuGo at all (0.280 vs L1, 0.170 vs L10). exp06c then ran twice for
~140 GPU-hours and beat it on nothing: top-1 flat, and all three ladder rungs
within noise at n=50. Both GRPO runs raised *training* reward while
`frac_reward_zero_std` climbed to 0.33 and 0.49 — sharpening the policy onto
moves it already preferred, not extending it. The full argument, and the cheap
pass@k check that would have caught it in two hours instead of six days, are in
ADR 0007 Amendment 1. **Do not start another GRPO finisher on an SFT policy
without running that check first.**

### The control plane — use it for anything longer than ten minutes

The GPU is shared and there is no sudo, so every long job is pausable:

```bash
bash src/model_training/jobctl.sh start  <stage> [args...]
bash src/model_training/jobctl.sh pause  <stage>     # give the card back
bash src/model_training/jobctl.sh resume <stage>     # same W&B run, same step
bash src/model_training/jobctl.sh status [stage]
bash src/model_training/jobctl.sh logs   <stage> [n]
```

Stages: `label`, `sft-rules`, `sft-play`, `grpo`, `ladder`. Trainers stop
within one optimizer step (`PauseCallback` sees `<output_dir>/PAUSE`, saves a
checkpoint, exits 0; `run_with_restart.sh` does not relaunch); chunked jobs
(labelling, ladder) lose at most one chunk / one game. `resume` replays the
environment frozen at `start` and reuses the stage's W&B run id, so a paused
run is one continuous curve.

### The pipeline, in order

```bash
# 1. positions (KataGo self-play; ~25 min for 3,500 games)
bash tmp/run_pipeline_v6.sh positions
# 2. KataGo labels (100 visits, ~30 positions/s, chunked and resumable)
bash src/model_training/jobctl.sh start label \
    --input data/positions_v6.jsonl --out-dir data/labels_v6 \
    --visits 100 --chunk-size 2000 --limit 180000 \
    --merge-to data/labels_v6_merged.jsonl
# 3. datasets (CPU only)
bash tmp/run_pipeline_v6.sh rules
bash tmp/run_pipeline_v6.sh play
# 4. training
bash src/model_training/jobctl.sh start sft-rules      # exp06a
bash src/model_training/jobctl.sh start sft-play       # exp06b
python src/model_training/merge_sft_v6.py              # -> v6b-merged
PREFLIGHT=1 python src/model_training/train_grpo_v6.py # pre-flight, 10 steps
bash src/model_training/jobctl.sh start grpo           # exp06c
```

**GPU footprint, and how it was brought down.** exp06c run 1 sat at **88.7 GB**;
run 2 does the same work in **47.1 GB** at ~30 s/step instead of 62 s. Three
changes, in order of how much each was worth:

- **`model_init_kwargs=dict(dtype="bfloat16")` — 16.4 GB.** TRL's
  `create_model_from_path` documents *"if not explicitly set, `dtype` defaults
  to `'float32'`"*, and the script hands it a path, so the 8B policy was loaded
  in fp32 (32.8 GB). `bf16=True` in `TrainingArguments` only drives autocast; it
  does not change how the weights are stored. The base is frozen under LoRA so
  it never needed fp32 master weights, and vLLM was always sampling from bf16
  weights — loading bf16 makes trainer and sampler agree (IS ratio stayed
  0.9998). **`train_sft_v6.py`'s rules stage takes the same path and was also
  fp32**; its play stage loads bf16 explicitly and was not affected.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — ~23 GB** of pure
  fragmentation (torch reserved 85.4 GiB while allocating 62.7 GiB).
- **`per_device_train_batch_size` 16 → 4** with `gradient_accumulation_steps`
  raised to match — ~10 GB. This lever bottoms out at 4: going to 2 saved
  nothing and doubled the step time. `gradient_checkpointing` is already
  TRL's default.

~47 GB is close to the floor for vLLM colocate: the trainer's 16.4 GB of
weights and vLLM's own 16.4 GB copy are both unavoidable, leaving KV cache
(~3 GB), activations (~4 GB) and ~6.6 GB of CUDA context, graphs and kernel
workspaces outside torch's allocator.

### Evaluation (`src/eval/`)

```bash
bash src/rank_eval/serve_llm.sh start                  # vLLM, base + adapters
python src/eval/rule_probe.py --model go-v5c --n 200   # board perception
python src/eval/topk_eval.py  --model go-v5c           # KataGo top-1/3/10
python src/eval/ladder.py --model go-v5c --opponent random --games 50
```

The ladder is the only measurement external to the reward: full games vs the
uniform-random bot, GnuGo L1 and GnuGo L10, komi 7, colours alternated, scored
by a GnuGo referee. GnuGo is not in the image — the binary is copied to
`tools/bin/gnugo` (gitignored) so the container can reach it through the mount.
Baselines for base / v4 / v5c: `docs/EXP06-EVIDENCE.md` §7.

**Superseded — v5c / exp05c (completed, W&B `lc4hyp23`):** the first run of this
generation that actually learns — core reward 0.401 → 0.492 over 1,500 steps
(~1.5× exp04's rate) with entropy held at 0.52 and length at 88 tokens, and
held-out eval core 0.4853 → 0.5059. Two dead runs preceded it, each
root-caused in ADR 0006:
- exp05 (W&B `tijdgbfj`, ~1490 steps): ~5× effective-step-size deficit
  (`scale_rewards="batch"` ~3× + TRL `sequence_mask` vLLM-IS tax ×0.59) —
  fixed by exp05b's two knobs (Amendment 2).
- exp05b (~2000 steps): TRL 1.9.2 upstream bug ([trl#5312]) — with
  `vllm_enable_sleep_mode=True`, `generate()` calls
  `collective_rpc("reload_weights")` *after* `sync_weights()`, reloading the
  **base model from disk** every step; all rollouts and evals in exp05/05b
  came from the frozen base policy. `train_grpo_v5.py` now monkey-patches
  the fix (mirrors unreleased TRL PR #5313; remove when a TRL release ships
  it), validated by a checkpoint-initialized smoke (Amendment 3).

Watch on W&B: `importance_sampling_ratio/mean` ~0.99 and *stable* (exp05b
decayed 1.0→0.66 = sync broken again) — currently 0.992; core-reward slope —
holding; `frac_reward_zero_std` — **at ~23%, above the <15% target**, flat
since step 750; sustained growth past ~30% means exp04's collapse is back.
```bash
python src/data_acquiring/get_train_ready_data/prepare_v5_split.py   # once: leakage-safe train/eval split

# Long runs: always launch through the wrapper. exp05c hit a random C-extension
# crash (`none_dealloc`) at step 1616; the wrapper resumes from the newest
# checkpoint and refuses to restart-loop on a genuinely broken config.
WANDB_RUN_ID=lc4hyp23 WANDB_RESUME=allow \
  bash src/model_training/run_with_restart.sh

# Bare invocation (smoke tests, fresh experiments):
python src/model_training/train_grpo_v5.py       # RESUME_FROM=auto to continue
```
- **Datasets:** `data/training_data_v5_train.jsonl` (105,596 rows) + `data/eval_positions_v5.jsonl` (502 held-out positions, split by source game — row-wise splitting would leak augmentation variants)
- **Output:** `runs/Qwen3-8B-GRPO-Go-Pro-v5c` (the dead runs left `…-v5/checkpoint-{500,1000}` and `…-v5b/checkpoint-{500,1000,1500}`; kept as evidence)
- **Reward:** v4 gate + core unchanged, plus a **reasoning layer** (`reward_v5.py`): coordinate mention +0.05, length window down to −0.1, group dedup down to −0.1. CPU tests: `python src/model_training/test_reward_v5.py`
- **Config vs v4:** lr **2e-6** constant, **warmup_steps=100** (absolute), **max_steps=10000**, **num_generations=16**, grad_accum=8, **temperature=1.15**, **epsilon_high=0.28**, **scale_rewards="group"** (exp05b; exp05's `"batch"` shrank gradients ~3×), **vllm_importance_sampling_mode="token_truncate"** (exp05b; the `sequence_mask` default taxed every gradient ×0.59), adaptive entropy (target 0.5), eval every 500 steps, **`save_steps=200`** (must stay below the crash interval; note exp05c actually saved every 500 because a resumed run keeps the checkpoint's value — see Pitfalls), `save_total_limit=6`, vLLM colocate with **`vllm_enable_sleep_mode=False`** (Amendment 5; `USE_VLLM=False` in the script to fall back entirely)
- **GPU footprint:** ~**88.7 GB of 97.9 GB (90.6%)**, steady state, since sleep mode was disabled. Shared server — coordinate before launching. **About 16 GB of that is waste:** `train_grpo_v5.py` passes `model=MODEL_NAME` to `GRPOTrainer` with no `model_init_kwargs`, and TRL's loader defaults to fp32, so exp05/05b/05c all trained a frozen LoRA base in float32. Fix as v6 did — `model_init_kwargs=dict(dtype="bfloat16")` — then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (torch reserves 85.4 GiB while allocating only 62.7 GiB), then a smaller `per_device_train_batch_size`, and only then lower `vllm_gpu_memory_utilization` (tight below 0.2: the 8B weights alone need ~16 GB). v6 took the same job from 88.7 GB to 47.1 GB this way
- **Requires:** TRL ≥1.8 — Dockerfile pins `trl==1.9.2` + vLLM `0.25.1+cu129` (GitHub wheel) on a **CUDA 12.9** base. The 12.9/cu129 combination is forced by the host's 12.8 driver (570.x, no sudo): cu130 wheels won't initialize, vLLM's bundled flash-attention is PTX-only for sm_120 (driver can't JIT it) so the script injects `attention_backend=FLASHINFER`, and flashinfer's sm_120 JIT needs nvcc ≥12.9 in the container. The script fails fast if a required knob is missing. Smoke-tested 2026-08-04: ~40s/step, ~68 min per full eval, est. 5.5 days for 10k steps
- **Stopping rule:** eval reward flat for 4 consecutive evals (2,000 steps) → stop manually. Note this rule assumes "learned then plateaued" — a curve that is flat *from step 0* is a bug, not a plateau; triage it with the recipe under Pitfalls instead of waiting out 2,000 steps
- **Resume:** `RESUME_FROM=auto` (newest checkpoint in `OUTPUT_DIR`) or a checkpoint path; a crash costs up to `save_steps` = 500 steps ≈ 5 h
- **Why all of it:** `docs/adr/0006-entropy-preserving-grpo-config-v5.md`

**Previous — v4 (exp04, completed):**
```bash
python src/model_training/train_grpo_v4.py
```
- **Dataset:** `data/training_data_v4.jsonl`
- **Output:** `runs/Qwen3-8B-GRPO-Go-Pro-v4`
- **Format:** `REASONING:` + `MOVE:` (no `</think>` scaffold)
- **`max_completion_length`:** 512
- **Rewards:** gate (format + empty intersection) + **log-scaled policy** + **scoreLead rank** among legal moves, with **adaptive weights** from root winrate "closeness"
- **Logs:** `src/model_training/logs/grpo_training_rollouts_v4.jsonl`
- **LoRA:** `r=16`, `lora_alpha=32`, dropout `0.05`, all projection layers
- **Batch:** `per_device_train_batch_size=16`, `num_generations=8`, `gradient_accumulation_steps=4`
- **Checkpoints:** every 500 steps

**Legacy — v3:**
```bash
python src/model_training/train_grpo_v3.py
```
- Dataset: `data/training_data_augmented_shuffled_v3.jsonl`
- Output: `runs/Qwen3-8B-GRPO-Go-Pro-v3`
- Composite: `0.5×R_policy + 0.3×R_score + 0.2×R_winrate`; `max_completion_length` 1024

**Other:** `train_grpo.py` (7B v1), `train_grpo_laptop.py` (0.5B ≤12GB), `train_grpo_local.py` (smoke-test, 5 steps).

**VRAM:** Qwen3-8B GRPO needs **~68GB+** (RTX PRO 6000 98GB). v1 Qwen2.5-7B needs ≥48GB. Adjust batch/gen if OOM.

---

## Testing & interactive play

```bash
python src/model_training/test_reward_v5.py          # no GPU — v5 reward unit tests
python src/model_training/test_model_interactive.py  # must use enable_thinking=False + v4 system prompt if testing v4
```

---

## Reward stacks (short)

**v5 (`train_grpo_v5.py` + `reward_v5.py`):** v4 gate + core unchanged, plus
reasoning layer in `[−0.2, +0.05]`: coordinate mention (+0.05), length window
(<200 chars → down to −0.1), within-group bigram-overlap penalty (down to
−0.1; breaks same-move reward ties → fewer zero-variance groups). Logging v5.

**v4 (`train_grpo_v4.py`):**
1. **Gate:** no `MOVE:` → −1; illegal coord / occupied → −0.5; legal on `.` → 0.
2. **Core:** `w_policy × R_policy_log + w_rank × R_rank` (rank = percentile by **scoreLead** over KataGo-evaluated legal moves). Weights depend on **root_winrate** closeness to 0.5.
3. **Logging:** non-scoring; JSONL v4.

**v3 (`train_grpo_v3.py`):** gate + `0.5×policy + 0.3×score + 0.2×winrate` + logging v3.

**v1 (`train_grpo.py`):** format/tags + outcome regret (`chosen_wr − 1.5 × (best_wr − chosen_wr)`) + thinking-quality (50–800 chars) + logging.

---

## Edge deployment & Lizzie integration

### v6b (Qwen3-8B) — current

```bash
bash src/deployment/export_gguf_model_v6.sh      # merged v6b -> Q4_K_M, CPU only
g++ -std=c++17 -O2 -o tools/bin/gtp_proxy_v6 src/interception/gtp_proxy_v6.cpp -lpthread
python src/interception/test_gtp_proxy_v6.py tools/bin/gtp_proxy_v6
```

`gtp_proxy_v6.cpp` also builds on Linux, so the whole path can be tested here
against `llama-server`. The test compares its prompt byte for byte with
`play_v6.py`. Two v4 proxy habits it drops: sending the whole game as "Last
moves" (training used the last 8) and appending `/no_think` (the GGUF's chat
template has thinking switched off instead). `/tmp` is mounted noexec on this
server; build into `tools/bin/`.

### v4 (Qwen3-8B) — proven

Full pipeline: **LoRA merge → GGUF Q4_K_M → LM Studio → C++ GTP proxy → Lizzie**.

**Quantize (Linux/Docker):**
```bash
bash src/deployment/export_gguf_model_v4.sh
```
Merges LoRA from `runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-3000` into Qwen3-8B, converts to FP16 GGUF, quantizes to `qwen3-8b-go-v4-Q4_K_M.gguf` (~5GB).

**Build proxy (Windows, Developer Command Prompt):**
```bat
cd src\interception
cl.exe /std:c++17 /EHsc /utf-8 /W4 /O2 gtp_proxy_v4.cpp /Fe:gtp_proxy_v4.exe /link ws2_32.lib
```

**Run:** Load GGUF in LM Studio → Start Server (port 1234) → point Lizzie engine to `gtp_proxy_v4.exe`.

**Features:**
- Full 9×9 board state with Go capture logic
- ASCII board + move history + valid empty coords sent to LLM (matches training prompt format)
- Model reasoning (`REASONING: ... MOVE: ...`) printed to **stderr** → visible in Lizzie's GTP Console
- `<think>` tags stripped automatically; only user-facing reasoning shown
- Invalid move → auto-fallback to `pass`

### Base model comparison (Qwen3-8B un-fine-tuned)

`gtp_proxy_v4_base.cpp` / `gtp_proxy_v4_base.exe` — identical to v4 proxy but points at the **base Qwen3-8B** GGUF (download `Qwen3-8B-Q4_K_M.gguf` from [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) on HuggingFace).

```bat
cl.exe /std:c++17 /EHsc /utf-8 /W4 /O2 gtp_proxy_v4_base.cpp /Fe:gtp_proxy_v4_base.exe /link ws2_32.lib
```

LM Studio can load one model at a time on 8GB VRAM. Switch between fine-tuned and base by swapping models + Lizzie engine.

### Legacy v1 (Qwen2.5-7B) — proven

- Script: `src/deployment/export_gguf_model.sh`
- Proxy: `gtp_proxy.cpp` / `gtp_proxy.exe`
- Model: `qwen-7b-go-Q4_K_M.gguf` (on HF: `brightonliuzZ/qwen2.5-7b-go`)

### LM Studio notes (v0.4.7+)

- **Model identifiers** use `publisher/model@quant` format (e.g. `qwen/qwen3-8b@q4_k_m`), **not** raw filenames. Custom/manually-loaded GGUFs may still use filenames. Check the error message if loading fails.
- **Thinking mode:** Qwen3 models default to thinking mode. Disable via: `max_tokens: 4096` (large enough for thinking + response), `/no_think` appended to system prompt, and `"chat_template_kwargs": {"enable_thinking": false}` in the API payload. All three are set in the v4 proxy source.

### Alternative inference backends

- **llama.cpp server:** `./llama.cpp/build/bin/llama-server -m <model>.gguf --port 1234` — same `/v1/chat/completions` API, no proxy changes needed.
- **Ollama:** install from [ollama.com](https://ollama.com/), create a `Modelfile`, change `LM_STUDIO_PORT` to `11434`.

See **`src/interception/GTP_PROXY_GUIDE.md`** for full setup guide.

---

## Paths to edit before runs

| Script / area | What to check |
|----------------|---------------|
| `run_katago_analysis.py` | `KATAGO_EXE`, `CONFIG_FILE`, `MODEL_FILE`, `MAX_LIMIT` (default 100) |
| `train_grpo_v5.py` | `TRAIN_DATASET_PATH`, `EVAL_DATASET_PATH`, `OUTPUT_DIR`, `USE_VLLM`; env `RESUME_FROM` |
| `run_with_restart.sh` | env `MAX_RESTARTS`, `MIN_HEALTHY_SECONDS`, `WANDB_RUN_ID` (reads `OUTPUT_DIR` from the trainer) |
| `src/data_acquiring/get_train_ready_data/prepare_v5_split.py` | `INPUT_FILE`, `EVAL_TARGET`, `SEED` |
| `train_grpo_v4.py` | `DATASET_PATH`, `OUTPUT_DIR` |
| `train_grpo_v3.py` | `DATASET_PATH`, `OUTPUT_DIR` |
| `train_grpo.py` | `DATASET_PATH`, `OUTPUT_DIR` |
| `filter_9x9.py` | `INPUT_DIR`, `OUTPUT_DIR` |
| `prepare_v4_dataset.py` | `INPUT_FILE`, `OUTPUT_FILE`, lopsided thresholds |
| `export_gguf_model_v4.sh` | `LORA_CKPT_PATH` (now `checkpoint-5000`; the published GGUF came from the lost `checkpoint-3000`), `BASE_MODEL` |
| `export_gguf_model.sh` | `LORA_CKPT_PATH` (defaults to `runs/Qwen2.5-7B-GRPO-Go-Pro-v2/checkpoint-1000`) |
| `gtp_proxy_v4.cpp` | `LM_STUDIO_MODEL`, `LM_STUDIO_HOST`, `LM_STUDIO_PORT` |
| `gtp_proxy_v4_base.cpp` | `LM_STUDIO_MODEL` (must match LM Studio's identifier for the base model) |

---

## Pitfalls (lessons learned)

- **Native Qwen3 thinking in GRPO:** disable with `enable_thinking=False` or generations truncate before `MOVE:`. In training, Qwen3's native mode can produce 500+ tokens of `<think>` before any useful output.
- **LM Studio thinking mode (inference):** even with `enable_thinking=False`, LM Studio may route Qwen3 output to `reasoning_content` instead of `content`, causing empty responses. Fix: set `max_tokens: 4096` and append `/no_think` to system prompt. See "LM Studio notes" section above.
- **LM Studio model identifiers (v0.4.7+):** models downloaded via LM Studio search use `publisher/model@quant` format, not filenames. Manually loaded GGUFs may differ.
- **Augmentation dropped valid-coordinate lists:** v4 dataset script restores them; training prompts must include them for legality.
- **Lopsided positions:** most training rows had root winrate near 0 or 1 — v4 downsamples those and uses rank-based core reward so signals aren't dominated by saturated winrate deltas.
- **GRPO:** `num_generations` must divide evenly into batch settings (common crash if misaligned).
- **Cold start:** binary gate only gives weak gradients; partial credit (−1 / −0.5 / 0) helps early training.
- **Windows compilation:** `cl.exe` requires **Developer Command Prompt for Visual Studio**, not regular PowerShell. Alternative: MinGW `g++ -std=c++17 -O2 -o proxy.exe proxy.cpp -lws2_32`.

### GRPO / TRL training — the flatline family

exp05, exp05b and exp05c between them burned ~5 days of GPU on runs whose
reward curves were flat. All three causes were invisible in the reward panels
alone. **Before committing to any multi-day run, do the pre-flight below.**

- **Pre-flight (30 minutes, catches all three):** run ~10 steps twice — once
  from the base model, once initialized from a *trained* checkpoint
  (`PeftModel.from_pretrained(base, ckpt, is_trainable=True)` passed as
  `model=`, with `peft_config=None`). If the two runs produce the same reward
  level, generation is not seeing the trained weights. Then check
  `sampling/importance_sampling_ratio/mean` ≈ 0.99 on step 1.
- **A flat reward curve does not mean "the config is wrong."** Triage in this
  order, all cheap and offline (`tmp/discriminate_v5.py` does 1–3):
  1. `‖lora_B‖_F` across consecutive checkpoints (`lora_B` starts at exactly
     0) — flat/tiny ⇒ the *trainer* is not learning; growing ⇒ it is, and the
     problem is downstream in generation.
  2. Rescore real rollout completions from the log under base vs
     base+checkpoint. Per-token IS ratio ≈ 1.0 ⇒ the policy never moved.
  3. `importance_sampling_ratio/mean` **trend**: a constant <1 value is a
     gradient tax; a monotonic decay (1.0 → 0.66) means trainer and sampler
     are diverging, i.e. **weight sync is broken**.
  4. Rollout log: ring distribution of moves, early window vs late. Frozen
     distribution + frozen text = generation from a frozen policy.
- **Silent gradient shrink (exp05, ~5× too slow):** `scale_rewards="batch"`
  divides advantages by the batch-wide std instead of the per-group std (~3×
  smaller), and TRL's default `vllm_importance_sampling_mode="sequence_mask"`
  multiplies each sequence's loss by exp(Σ per-token logp diff) — a ~×0.59 tax
  from harmless per-token kernel mismatch. **Use `scale_rewards="group"` and
  `vllm_importance_sampling_mode="token_truncate"`** unless you can defend
  otherwise; both are set in `train_grpo_v5.py`.
- **vLLM sleep-mode weight sync (exp05b, [trl#5312]):** with
  `vllm_enable_sleep_mode=True`, TRL ≤1.9.2 calls
  `collective_rpc("reload_weights")` inside `generate()` *after*
  `sync_weights()`; with no arguments that **reloads the base model from
  disk**, so every rollout and every eval comes from the frozen base policy.
  `train_grpo_v5.py` monkey-patches the fix (mirrors TRL PR #5313, merged
  2026-07-28, unreleased as of 1.9.2). **Delete the patch once a TRL release
  contains #5313** — check before upgrading TRL.
- **`frac_reward_zero_std` lies under `scale_rewards="batch"`:** TRL derives
  it from whichever std the scaling mode produced, so under `"batch"` it reads
  ~0 regardless. Only comparable across runs that use `"group"`.
- **Reward-scale changes make curves incomparable across experiments** (ADR
  0002); compare rank/eval metrics, not raw reward, when the stack changed.

### v6 generation — control plane, data and evaluation (2026-08-23)

- **A run directory created inside the container is root-owned**, so the host
  user cannot write the `PAUSE` flag into it — `touch` fails and, if the exit
  code is not checked, the pause silently does nothing. `jobctl.sh` sets and
  clears the flag through `docker exec` and then verifies it is visible.
- **`resume` must replay the environment `start` ran with.** jobctl freezes the
  resolved stage environment in `runs/.jobctl/<stage>/env`; without that, a
  resume typed without the original `JOBCTL_ENV` launched a *different* stage
  into a different output directory. (The wrapper's fast-failure guard caught
  it, which is what that guard is for.)
- **Never run the vLLM server and KataGo on the card at the same time.**
  Twice in one afternoon the engine went to `Running: N reqs,
  0.0 tokens/s` and stayed there until every client request timed out — once
  with an in-process eval callback also running, once with only KataGo
  labelling alongside. `EngineCore` sat at 200 % CPU throughout, which points
  at a FlashInfer JIT/autotune for a batch shape it had not seen, starved of
  the GPU. The second stall threw away 50 finished games (they run in
  lockstep, so one dead request kills the whole batch). Serialise the two
  jobs; `ladder.py` uses a 900 s timeout and `--batch-games` well below
  `--games` so a stall costs a batch, not a run. Changing `--max-num-seqs`
  also invalidates the autotune cache and pays the warm-up again at startup.
- **The same symptom has a second, unrelated cause: CUDA-graph capture. Serve
  evaluations with `ENFORCE_EAGER=1`.** 2026-09-20, serving exp06c2 for the
  ladder, the engine wedged the same way (`Running: 8 reqs, 0.0 tokens/s`,
  `/v1/models` still answering 200 — so a health check must be a real
  generation, not a liveness ping). Distinguishing it from the entry above:
  `EngineCore` was at 6.8 % CPU, not 200 %, and the host was idle (load 4.6 on
  48 cores). **The tell is that it dies at batch turnover:** every attempt
  completed exactly `--batch-games` games and then hung. A first, "successful"
  8-game probe had only ever run one batch. Ruled out by direct test: LoRA
  (8-way bursts against base and adapter both clean), request size (500-token
  prompts, 512 completions, 8 rounds clean), concurrency, and CPU starvation.
  vLLM captures graphs at sizes `[1,2,4,8,16]` and specialises them per LoRA
  (`cudagraph_specialize_lora`), so batch turnover is when a fresh
  specialisation is needed. `--enforce-eager` fixes it and costs ~3× in
  throughput (a batch of 8 ladder games: 7 min → 23 min) — a ladder that
  finishes beats one that does not. Six ladder runs and ~2.5 GPU-hours were
  lost to this before the pattern was seen.
- **`VLLM_ATTENTION_BACKEND` no longer exists in vLLM 0.25.1.** It is not in
  `vllm.envs`, so `-e VLLM_ATTENTION_BACKEND=FLASHINFER` is accepted by Docker,
  visible in `docker exec ... env`, and **silently ignored** — vLLM then logs
  `Using FLASH_ATTN attention backend out of potential backends: [...]`. The
  backend is now an engine argument: `vllm serve --attention-backend
  FLASHINFER` (`serve_llm.sh` sets it; `train_grpo_v6.py` passes the
  equivalent `attention_backend=` kwarg into TRL's `LLM` constructor). Confirm
  from the log line `Using AttentionBackendEnum.FLASHINFER backend.` Every
  served evaluation before 2026-09-20 — including the base/v4/v5c/v6b ladder
  baselines — ran on FLASH_ATTN.
- **An interrupted game is not a played game.** `ladder.py` writes a row with
  `reason="interrupted"`, `won=False` and no genmoves for every game in flight
  when the endpoint dies. `--results` is resumable by game index, so those rows
  made a resume skip those games forever *and* `summarise()` counted them as
  losses — 48 phantom losses across three v6c2 ladders, with nothing in the
  output to show for it. Both `done_games()` and `summarise()` now drop them.
- **A dead endpoint must be fatal in an evaluation.** `ladder.py` used to
  return `""` after three failed requests, which the engine turns into a pass —
  a stalled server would quietly produce a game full of forced passes and a win
  rate that looks like a measurement. It now raises.
- **Write per-game, not per-batch.** The ladder wrote results only after a
  whole 16-game chunk; for 20 minutes it looked stuck and the first kill threw
  away real games.
- **`PYTHONUNBUFFERED=1` on every `docker exec -d`**, or the log file stays
  empty for the whole run and there is nothing to watch. `jobctl.sh` sets it.
- **Position rows carry the rendered board and the ko point**, not just the
  move list. Rebuilding every prefix of every game by replay is quadratic:
  3,500 games x 80 moves would be ~11 million `Board.play` calls (two grid
  deep-copies each) before a single training example exists.
- **"Should this player pass" is not "no move gains score against the root".**
  The root value *is* the search's estimate of the best move, so
  `max(move) - root <= 0` is a coin flip on search noise: measured on 556
  self-play positions it called 10 of the first 20 moves of games "pass" and
  none of the positions that actually ended in two passes. Use "PASS is
  KataGo's top move by policy", which is also how the play data defines a
  terminal position.
- **Balance the binary rules tasks.** PASS is right in ~4 % of positions and a
  true eye exists in a minority of them; sampled naturally, "always answer NO"
  would score 0.96 and 0.9. The generators enforce a 50/50 split.
- **The completion mask is worth an explicit guard.** `train_sft_v6.py` runs
  one batch through the collator before training and refuses to start if
  nothing is masked — `completion_only_loss` silently degrading to
  "train on the prompt too" is exactly the kind of failure that looks healthy
  in the loss curve.

### Container & CUDA environment

- **Never pipe `docker build` into `tail`/`head`.** The pipe swallows the exit
  code: a build that died on "no space left on device" reported success and
  the failure only surfaced hours later. Run it unpiped, or check
  `${PIPESTATUS[0]}`.
- **`docker exec` with a heredoc needs `-i`**, otherwise stdin is not
  forwarded and the script silently does nothing.
- **Blackwell (sm_120) on this host's 12.8 driver** needs the whole chain in
  the Dockerfile comments: cu129 wheels (not cu130), CUDA 12.9 base image (for
  flashinfer's JIT), and `attention_backend=FLASHINFER` injected into TRL's
  vLLM constructor. Misleading symptom to recognise: flashinfer reports
  "requires GPUs with sm75 or higher" when the real error is "SM 12.x requires
  CUDA >= 12.9".
- **vLLM sizes its KV cache for the model's native context** (40,960 tokens
  for Qwen3) and refuses to start inside a small memory budget — cap it with
  `vllm_max_model_length`.
- **transformers 5.x `apply_chat_template(tokenize=True)` returns a dict,**
  not a list of ids — `len()` on it gives 2 and silently corrupts any
  prompt-length measurement. Use `tokenize=False` then tokenize explicitly.

### Running long jobs

- **Random C-extension crashes are expected on multi-day runs.** exp05c died
  at step 1616 with `Fatal Python error: none_dealloc` (refcount bug in a C
  extension — vLLM/FlashInfer/Triton/numba are all loaded). Nothing to fix in
  the config. **Launch through `src/model_training/run_with_restart.sh`**,
  which resumes from the newest checkpoint, keeps the W&B curve continuous
  (`WANDB_RUN_ID=<id> WANDB_RESUME=allow`), and refuses to restart-loop on a
  genuinely broken config (3 fast failures ⇒ abort).
- **`save_steps` must stay below the observed crash interval.** exp05c's
  second crash came 3.6 h in while checkpoints were 5.3 h apart (500 steps ×
  38 s), so the restart rolled back from step 1834 to 1500 and was on course
  to repeat that forever — **progress can livelock with no error message**,
  and the wrapper's fast-failure guard cannot see it because each attempt runs
  for hours. `save_total_limit` caps the disk cost regardless of the interval,
  so shortening it is nearly free.
- **`save_steps` / `eval_steps` / `logging_steps` cannot be changed on a
  resumed run.** `DefaultFlowCallback` reads `state.save_steps`
  (`transformers/trainer_callback.py:586`), and
  `TrainerState.load_from_json()` restores that value from the checkpoint
  (`trainer.py:1556`), **silently overriding `args.save_steps`**. The script
  now sets 200, but exp05c resumed from a checkpoint written under 500 and
  kept saving every 500 steps for the rest of the run — `training_args.bin`
  said 200, `trainer_state.json` said 500, and the state won. No warning is
  emitted. These knobs only take effect on a **fresh** run; to change one
  mid-flight you must edit `trainer_state.json` in the checkpoint you resume
  from.
- **vLLM sleep mode is a liability on long runs** (disabled since ADR 0006
  Amendment 5). Sleep level 2 frees vLLM's weights, and every `wake_up()` must
  re-map ~16 GB of *physical* memory while torch holds most of the card
  (measured: 62.7 GiB allocated vs **85.4 GiB reserved** — a 22.7 GiB
  fragmentation gap). exp05c crash #2 was exactly that:
  `CUDA Error: out of memory at cumem_allocator.cpp:163` inside
  `sync_weights() → wake_up()`. Turning it off also makes the trl#5312 patch
  inert, since both it and TRL's buggy `reload_weights` sit behind the same
  `enable_sleep_mode` guard. Cost: 48.6 GB → 88.7 GB steady state.
- **A training script must support resume from day one.** `trainer.train()`
  with no arguments cannot continue a crashed run; `train_grpo_v5.py` takes
  `RESUME_FROM=auto` (or a checkpoint path). A crash costs up to `save_steps`
  of progress — at 500 steps × ~38s that is ~5 hours.
- **In tmux, detach with `Ctrl-B` then `D`.** Typing `exit` inside the window
  ends the shell, and the last window closing destroys the session (harmless
  for data — checkpoints and logs are on disk — but the scrollback with the
  crash traceback goes with it).
- **Smoke-test copies must redirect every output path**, including the final
  `trainer.save_model(OUTPUT_DIR)` — a sed-generated smoke copy once wrote
  into the real run directory. Also `PYTHONPATH=src/model_training` when
  running a copy from `tmp/`, or `reward_v5` will not import.

---

## HuggingFace repos

| Repo | Contents | Use case |
|------|----------|----------|
| [brightonliuzZ/qwen3-8b-go-v6b](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v6b) | `qwen3-8b-go-v6b-Q4_K_M.gguf` (exp06b) | **Primary deployment model** |
| [brightonliuzZ/qwen3-8b-go-v4](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v4) | Full-precision merged model + `qwen3-8b-go-v4-Q4_K_M.gguf` | v4 deployment |
| [brightonliuzZ/qwen2.5-7b-go](https://huggingface.co/brightonliuzZ/qwen2.5-7b-go) | Legacy 7B full-precision merged model + `qwen-7b-go-Q4_K_M.gguf` | Legacy deployment |
| [brightonliuzZ/grpo-go-checkpoints](https://huggingface.co/brightonliuzZ/grpo-go-checkpoints) | Raw LoRA checkpoints, full and resumable (adapter + optimizer + scheduler + RNG): `v1/checkpoint-800`, `v2/checkpoint-1000`, `v3/checkpoint-500`, `v4/checkpoint-{1500,5000}`, **`v5c/checkpoint-5000`** (exp05c, best held-out eval), and the v6 generation's three adapters — `v6a/` (rules SFT), **`v6b/` (the release model: 1.000 vs random, 0 illegal)** and `v6c2/` (GRPO, published for reproducibility, no improvement over v6b). Folder names mirror the local `runs/…-<suffix>/` directory, **not** the CONTEXT.md generation numbering | Resuming / research |
| [brightonliuzZ/katago-grpo-datasets](https://huggingface.co/datasets/brightonliuzZ/katago-grpo-datasets) | `training_data_augmented_v3.jsonl` | Data / research |
| [brightonliuzZ/qwen2.5-7b-and-qwen3-8b-go-GGUF-legacy](https://huggingface.co/brightonliuzZ/qwen2.5-7b-and-qwen3-8b-go-GGUF-legacy) | Older GGUF releases | Historical reference |

### What are the non-GGUF files in a model repo?

Each model repo (`qwen3-8b-go-v4`, `qwen2.5-7b-go`) contains two categories:

**For most users — just download the `.gguf` file** and load it in LM Studio.

**Full-precision files (for fine-tuning / re-quantizing only):**

| File(s) | Purpose |
|---------|---------|
| `model-000XX-of-000XX.safetensors` | Model weights shards (~5 GB each). Needed for training or re-quantizing. |
| `config.json` | Architecture config. Required to load in Python (`transformers`). |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` | Tokenizer — text ↔ token IDs. Required for training and Python inference. |
| `generation_config.json` | Default generation params (temperature, max tokens, etc.). |
| `chat_template.jinja` | Conversation formatting template. |
| `added_tokens.json`, `special_tokens_map.json` | Special tokens added during fine-tuning. |
| `.gitattributes` | Marks safetensors shards as git-lfs blobs. Not a model file. |

---

## Server notes (yumingz5-linux-ml)

Account: `tyliu`. No sudo access. Shared server — do not run jobs that monopolize GPU without coordination.

### File permission issue (Docker-created files)

Training runs and LoRA merge scripts run inside Docker as root. Files they create are owned by **root**, so `rm -rf` on those directories fails for `tyliu`.

**Fix — use Docker to delete:**
```bash
docker run --rm \
  -v /home/tyliu/katago_workspace:/workspace \
  alpine rm -rf /workspace/<path-to-delete>
```
`alpine` is a ~5MB image that auto-pulls. If no internet, substitute with an already-present image (e.g. `katago-llm`).

Regular `rm` (single files) works as long as the **parent directory** is `tyliu`-owned — it will prompt for write-protected files but succeed.

### HuggingFace upload gotchas on this server

- **Always add `--repo-type=model`** (or `dataset`) to both `hf upload` and `hf upload-large-folder` — the latter errors without it.
- **`hf upload-large-folder` writes metadata inside the source folder.** If the source folder is root-owned (Docker-created), this fails. Use `hf upload` instead — it does not write into the source directory.
- **Xet cache may be root-owned** (`~/.cache/huggingface/xet/`). If `hf upload` crashes on xet permission errors, redirect:
  ```bash
  mkdir -p ~/xet_cache_new
  export HF_XET_CACHE=~/xet_cache_new
  ```
  To make permanent: `echo 'export HF_XET_CACHE=~/xet_cache_new' >> ~/.bashrc`
- **Repo rename** (no CLI command — use Python):
  ```python
  from huggingface_hub import HfApi
  HfApi().move_repo(from_id='user/old-name', to_id='user/new-name', repo_type='model')
  ```

---

## Local workspace layout (post-recovery, 2026-08-02)

Everything below was verified present on 2026-08-02 after the workspace was
rebuilt. See [`docs/RECOVERY-2026-05-06.md`](./docs/RECOVERY-2026-05-06.md) for
what happened and how each item got here.

| Path | Size | Role |
|------|------|------|
| `data/training_data_v4.jsonl` | 0.8 G | v4 training dataset — 113,404 records |
| `data/training_data_augmented_shuffled_v3.jsonl` | 1.8 G | v4 dataset source — 270,000 records |
| `data/training_data_augmented_v3.jsonl` | 1.8 G | From HF; the only surviving dataset of the incident |
| `data/training_data_quality_filtered_v3.jsonl` | 0.1 G | 16,875 records, reconstructed from the augmented file |
| `runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-5000` | | v4 LoRA, furthest trained (step 5000, epoch 0.35) |
| `runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-1500` | | v4 LoRA (step 1500, epoch 0.11) |
| `runs/Qwen2.5-7B-GRPO-Go-Pro-v1/checkpoint-800` | | v1 latest (also on HF) |
| `runs/Qwen2.5-7B-GRPO-Go-Pro-v2/checkpoint-1000` | | v2 latest (also on HF) |
| `qwen3-8b-go-v4-Q4_K_M.gguf` | 5.0 G | Deployment GGUF (from HF; built from the lost checkpoint-3000) |
| ~~`merged-qwen3-8b-go-v4/`~~ | — | Full-precision merged v4 — **deleted 2026-08-03 to free disk**. Re-download from HF `brightonliuzZ/qwen3-8b-go-v4` if needed (see `docs/RECOVERY-2026-05-06.md` for the command). |
| `KataGo_engine/katago` + `KataGo18b9x9.gz` | 0.2 G | Engine for data generation. **Needs CUDA 12 + cuDNN 9 — run it inside Docker, not on the bare host.** |
| `KataGo-1.16.4/`, `llama.cpp/`, `llama_env/`, `wandb/`, `squashfs-root/` | | Survived the incident untouched |

**Not present, and not recoverable** (details in the recovery doc):
`data/json_output_with_topk_official.jsonl`, `data/training_ready_data_v3.jsonl`,
`runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-3000`, all
`src/model_training/logs/grpo_training_rollouts_*.jsonl`,
`model_quantization/`, `src/interception/python/`,
`src/data_acquiring/old_scripts/`, `demo_videos/`, the `katallm:v2` Docker image.

**Archived to HF in the 2026-04-06 cleanup** (deliberate, and it is why recovery
was possible at all): `merged-qwen3-8b-go-v4/` and `merged-qwen-7b-go/` →
`qwen3-8b-go-v4` / `qwen2.5-7b-go`; `qwen-7b-go-Q4_K_M.gguf` → `qwen2.5-7b-go`;
`training_data_augmented_v3.jsonl` → `katago-grpo-datasets`. FP16 GGUF
intermediates were deleted as regenerable.

---

## Progress snapshot (as of 2026-09-20)

| Item | Status |
|------|--------|
| v3 data + augmentation | Complete — on HF |
| v4 dataset | Complete — `training_data_v4.jsonl`, 113,404 rows |
| v4 training | Complete — checkpoints 1500 and 5000 local |
| v4 GGUF export | Complete — `qwen3-8b-go-v4-Q4_K_M.gguf` locally + on HF |
| v4 Lizzie integration | Complete — `gtp_proxy_v4.exe` with board tracking, capture logic, reasoning output |
| Base model in Lizzie | Complete — `gtp_proxy_v4_base.exe` with `Qwen3-8B-Q4_K_M.gguf` |
| v1 7B GRPO | Complete — W&B run `hardy-river-3` |
| v1 7B edge deployment | Complete — `qwen-7b-go-Q4_K_M.gguf` on HF |
| Workspace cleanup (2026-04-06) | Complete — ~150G freed, artifacts archived to HF |
| **Workspace recovery (2026-08-02)** | **Complete — see `docs/RECOVERY-2026-05-06.md`** |
| exp01–04 analysis (2026-08-03) | Complete — `notebooks/exp01-04_analysis.ipynb`, W&B curves cached |
| exp05 (v5) preparation (2026-08-03) | Complete — reward+script+tests+split+Dockerfile ready (ADR 0006) |
| exp05 run (2026-08-04→05) | **Stopped at ~1490 steps** — flatline; root cause = ~5× effective-step-size deficit (ADR 0006 Amendment 2); weight sync exonerated by `tmp/discriminate_v5.py` |
| exp05b run (2026-08-05→06) | **Stopped at ~2000 steps** — flat again; trainer learned (`‖lora_B‖`=1.05) but vLLM generated from frozen base: TRL 1.9.2 sleep-mode `reload_weights` bug (trl#5312, ADR 0006 Amendment 3) |
| **exp05c (v5c, 2026-08-06 →)** | **Complete (W&B `lc4hyp23`), superseded by v6 — first curve that learns: core 0.401→0.492 @1500 steps, eval core 0.4853→0.5059, entropy 0.52 stable. Crashed once at step 1616 (`none_dealloc`, random C-extension bug); resumed. Now launched via `run_with_restart.sh` (ADR 0006 Amendment 4)** |
| exp06a (v6 rules SFT, 2026-08-23→24, W&B `ca2953c3`) | Complete — 18,890 steps, 28.4 h. Rule probe on the v6 held-out split; the first v5-file probe result was invalid (leakage: 398 training examples were built from those boards) |
| exp06b (v6 play SFT, 2026-08-24→25, W&B `dd9e6686`) | Complete — 3,676 steps, 9.6 h. **The generation's release model**: top-1 0.356, top-3 0.611, legal 1.000; ladder 1.000 vs random with **0 illegal moves**, 0.280 vs GnuGo L1, 0.170 vs L10 — the project's first wins against GnuGo |
| exp06c run 1 (GRPO, 2026-08-29→09-01, W&B `b9993420`) | Stopped at 2,776/4,000 — held-out top-1 flat across 5 evals while train tier rose 0.439→0.490 and `frac_reward_zero_std` climbed to 0.33. Preceded by two aborted launches: `62cc1ec1` (OOM) and `34d4154e` (`entropy_target` 0.5 inherited from ADR 0006 drove entropy 0.10→0.51 and legality 1.000→0.335) |
| **exp06c2 (GRPO retry, 2026-09-16→19, W&B `e19f3e34`)** | **Complete — 4,000 steps, 72 h, and it changed nothing.** Dense tail reward, temperature 1.15, lr 3e-6, DAPO oversample 2.0; 8 held-out evals flat at top-1 0.36±0.024, all three ladder rungs within noise of exp06b. See ADR 0007 Amendment 1 |

### Known gaps to close

- ~~`checkpoint-1500` and `checkpoint-5000` exist only on this server~~ —
  **closed 2026-08-11:** v4's two checkpoints and v5c's `checkpoint-5000` are
  now on `brightonliuzZ/grpo-go-checkpoints`. Upload any new best checkpoint
  as soon as it exists; single-copy-on-this-server is exactly what made v4's
  `checkpoint-3000` unrecoverable.
- ~~**exp05c's numbers have never been checked against actual play.**~~ —
  **closed 2026-08-23:** the local ladder (`src/eval/ladder.py`) plays full
  refereed games against three opponents; base / v4 / v5c / v6b / v6c2 all have
  50-game results in `docs/eval/`. v5c wins 0.560 vs the random bot and 0.000
  against both GnuGo levels.
- ~~**No v6 model has been merged into a deployable artifact.**~~ — **closed
  2026-12-25:** v6b is quantized and published as `brightonliuzZ/qwen3-8b-go-v6b`,
  with its own proxy (`gtp_proxy_v6.cpp`). Checked on this server with
  `llama-server` on CPU; **not yet played through LM Studio + Lizzie on Windows**.
  The full-precision merged weights are only local, but can be rebuilt from the
  `v6b/` adapter with `merge_sft_v6.py`.
- v4 training reached epoch 0.35 of a 270,000-step schedule; v5c reached epoch
  0.45 of its own. Resuming either is possible from the checkpoints above.
