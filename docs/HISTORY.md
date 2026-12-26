# Earlier generations (v1 to v5)

The current model is v6, described in the [README](../README.md). This page keeps
the short record of what came before it. Training scripts for v1, v3, v4 and v5
are still in [`src/model_training/`](../src/model_training/).

Up to v5 the project trained with GRPO only: sample several answers per
position, score each one with a reward built from KataGo's evaluations, and push
the model toward the better ones.

| Generation | Base model | Script | What defined it |
|---|---|---|---|
| v1 | Qwen2.5-7B-Instruct | `train_grpo.py` | Reward on winrate regret: `wr_chosen - 1.5 × (wr_best - wr_chosen)`, plus format and reasoning-length terms |
| v3 | Qwen3-8B | `train_grpo_v3.py` | Legality gate, then `0.5 × policy + 0.3 × score + 0.2 × winrate` |
| v4 | Qwen3-8B | `train_grpo_v4.py` | Legality gate, then log-scaled KataGo policy and score-lead rank, weighted by how close the game is |
| v5 | Qwen3-8B | `train_grpo_v5.py` | v4's core reward, a small reasoning term, and settings that keep GRPO from collapsing |

There is no v2 dataset or script. The name survives only on a checkpoint.

## How they played

50 games per opponent, komi 7, colours alternated, one sampled answer per move.
Source: [EXP06-EVIDENCE.md §7c](EXP06-EVIDENCE.md).

| Model | vs random bot | vs GNU Go level 1 | vs GNU Go level 10 | Turns with no playable move, 150 games |
|---|---|---|---|---|
| Qwen3-8B, untuned | 6 wins | 0 wins | 0 wins | 1,063 |
| v4, checkpoint 5000 | 25 wins, 1 draw | 0 wins | 0 wins | 767 |
| v5 (exp05c), checkpoint 5000 | 28 wins | 0 wins | 0 wins | 526 |

v5's held-out reward rose from 0.485 to 0.522, yet it still could not count
liberties (11% correct) or find a capturing move (0%). A policy that picks a
random point near the opponent's last move scores 0.509 on the same reward. That
gap between reward and skill is why v6 teaches the rules first. The full argument
is in [ADR 0007](adr/0007-sft-first-v6-rules-then-play-then-grpo.md).

## v1 (Qwen2.5-7B)

About 312 curated positions, expanded to roughly 5,000 by board symmetry and
colour swap. GRPO with LoRA (`r=16`, `alpha=32`), learning rate `5e-6`, 8
generations per prompt, 1,000 steps.
[Training run on W&B](https://wandb.ai/brighton_zz-uc-san-diego/huggingface/runs/eb6zhzfo).

Measured on an RTX 4060 Laptop with 8 GB of VRAM, all layers on the GPU:

| Metric | Qwen2.5-7B v1, Q4_K_M |
|---|---|
| Throughput | ~42.5 tokens/s |
| Time to first token | ~0.52 s |
| File size | ~4.5 GB |

## v4 (Qwen3-8B)

**Data.** `training_data_v4.jsonl`, 113,404 positions, built from the 270,000
augmented v3 records by
[`prepare_v4_dataset.py`](../src/data_acquiring/get_train_ready_data/prepare_v4_dataset.py).
It restores the list of empty coordinates in every prompt and keeps only 30% of
the positions where one side has already won (root winrate above 0.95 or below 0.05).

**Reward.**

| Layer | Rule |
|---|---|
| Gate | No `MOVE:` gives -1. An occupied or invalid coordinate gives -0.5. A legal move gives 0 and continues |
| Core | `w_policy × log-scaled KataGo policy + w_rank × percentile rank by score lead`. The weights depend on how close the root winrate is to 0.5 |

**Training.** LoRA `r=16`, `alpha=32`, dropout 0.05. Learning rate `5e-6`, batch
16, gradient accumulation 4, 8 generations, completions up to 512 tokens.

## v5 (Qwen3-8B)

Two runs were stopped after their reward curves stayed flat, and both causes were
found and fixed: gradients scaled about five times too small, and a TRL 1.9.2 bug
that made vLLM sample from the untrained base model. The third run, exp05c,
trained normally. Details in [ADR 0006](adr/0006-entropy-preserving-grpo-config-v5.md).
