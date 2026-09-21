# Evidence base for designing exp06 (written 2026-08-22/23)

Everything measured or read while deciding what the next experiment should be.
Nothing here is a decision; decisions go into `docs/adr/0007-*.md` once taken.
Scripts referenced as `scratch/...` were copied to `tmp/exp06_prototypes/` (gitignored); originals were in the session scratchpad
(`/tmp/claude-1001/-home-tyliu-katago-workspace/1675e198-68b0-47fe-b89c-a8992d4509d2/scratchpad/`)
and are disposable; anything worth keeping must be copied into `src/`.

Sources already on disk and not repeated here: `docs/adr/0006-*.md` (why every
v5 knob is what it is), `config/exp05.yaml` (terminal v5 state + results),
`docs/RANK-EVAL-PLAN.md` (rank measurement, §4.1 local games),
`notebooks/exp01-04_analysis.ipynb`, `tmp/my_thoughts_on_after_exp05_OGS_3bots.md`
(the user's Go-expert reading of the OGS games).

---

## 1. What exp05c actually learned — a ruler for the core reward

`core = w_policy·R_policy_log + w_rank·R_rank` (unchanged since v4). Computed as
exact expectations on the 502 held-out positions (`scratch/reward_ruler/`):

| policy | mean core |
|---|---|
| uniform random over the prompt's valid list | **0.350** |
| uniform over line ≥ 3 (no edge, no second line) | 0.493 |
| uniform over points adjacent to the opponent's last move | 0.509 |
| **v5c checkpoint-5000 (eval)** | **0.522** |
| v4 ckpt-5000 served sanity check (contaminated: v4 trained on these games) | 0.577 |
| uniform over KataGo top-10 | 0.719 |
| KataGo policy sample (1 visit) | 0.909 |
| KataGo top-1 | 0.950 |

Translations: 0.522 ≈ "uniform over KataGo's top-27" ≈ "always KataGo's ~12th
choice" ≈ a 29 % top-1 / 71 % random mixture. **v5c's entire reward gain is
explained by Go-agnostic heuristics** (avoid the edge, play near the last move).

Top-k hit rate of the eval-pass generations in the rollout log (T = 1.15):

| eval pass (step) | top-1 | top-3 | top-10 |
|---|---|---|---|
| 500 | 4.2 % | 12.4 % | 39.8 % |
| 5000 | 3.8 % | 13.9 % | 43.0 % |
| 6000 | 3.4 % | 12.5 % | 42.2 % |
| reference: random | 1.8 | 5.4 | 17.9 |
| reference: uniform on line ≥ 3 | 4.1 | 11.7 | 36.7 |
| reference: KataGo policy sample | 58 | 87 | 97 |

**Top-1 agreement never exceeded 6 % at any point of training.** Rank quality did
not move; what moved was: illegal moves 10 % → 0 %, first-line moves 41 % → 1 %,
central-3×3 share 66 % (3× KataGo's rate).

Rollout text: chosen coordinate mentioned in 99–100 % of reasonings from step 1
(consistency bonus saturated immediately); reasonings ~400 chars (length
penalty never fires); same-prompt bigram-Jaccard across eval passes 0.10,
cross-prompt 0.07–0.08 — the text is position-independent boilerplate, and
`DEDUP_JACCARD_THRESHOLD = 0.35` is never reached. Tactical vocabulary stayed rare
or fell (capture 13.8 % → 6.7 %, atari 0.7 % → 0 %); generic words rose
(influence 56 → 78 %, center 84 → 92 %).

Training-set facts (5,000-row sample): an opponent group is in atari in 16 % of
positions and KataGo's top-1 captures it in 20 % of those; own group in atari in
24 %, top-1 escapes in 20 % of those → the label endorses a capture/escape in
only **3–5 % of all positions**. Move number p50 = 20; passes in 2.3 % of
histories; `root_winrate ∈ [0.05, 0.95]` in 40 %.

## 2. exp05c curves (from `checkpoint-6000/trainer_state.json`, `scratch/curves/`)

- Eval core slope per 1,000 steps: +0.015 (500–2000), +0.002 (2000–4000),
  +0.004 (4000–6000). 65 % of the total +0.037 landed by step 2000.
- `frac_reward_zero_std` 0.04 → 0.53 (train) and 0.17 → 0.53 (eval);
  corr(eval_zstd, Δeval_core) = −0.58. At step 5000 it is *worse* than exp04's
  30 % at the same step. Entropy (0.52–0.55) and length (~90 tok) were held —
  i.e. v5 cured the symptom exp04 showed, not the tie problem.
- `rewards/reasoning_quality` = +0.0500 with std 0 from step ~2500: the whole
  v5 reasoning layer was a constant offset.
- Gate < 1 % illegal by step ~650; dead weight after ~2k.
- Adaptive entropy coefficient ≈ 0 throughout; temperature 1.15 + eps_high 0.28
  held entropy alone.
- IS ratio drifted 0.999 → 0.971, logp diff 0.05 → 0.32 nats/token, accelerating
  in the last 1,000 steps — watch item for any future vLLM-colocate run.
- Step time 35.5 s, dominated by the 8 grad-accum micro-steps, not generation.
- exp04's train core at step 5000 (0.521) ≈ exp05c's (0.506–0.515).

## 3. Rule probe — can the models read the board at all? (`scratch/probe/rule_probe.py`)

100 questions per task generated from held-out positions with the `rank_eval`
Board class; greedy decoding, 512-token budget (non-thinking). "Capture" = an
opponent group is in atari and the model is asked which move captures.

| task | base (no-think) | v4 | v5c | base (thinking, 4k budget) |
|---|---|---|---|---|
| liberties of a named group (exact) | 11 % | 8 % | 10 % | **48 %** (57 % truncated at 4,096 tok) |
| list all groups in atari (exact set) | 18 % (0 % when any exist) | 9 % | 25 % (0 % when any exist) | 31 % (10 % when any exist; 69 % truncated) |
| capture move (n = 81) | **0 %** | 1 % | **0 %** | 18.5 % (68 % truncated) |
| legality YES/NO | 56 % (occupied called legal 84 %) | 48 % | 51 % | **94 %** |
| move task, core / legal | 0.414 / 100 % | 0.543 / 100 % | 0.514 / 100 % | 0.436 / 98 % |
| mean completion tokens (rule tasks) | 190–430 | 70–220 | 250–380 | **1,800–4,000** |

Training changed nothing about board perception: v5c cannot count liberties,
cannot find a capture, and calls occupied points legal. The 0.52 policy sits on
top of zero rule knowledge.

### 3b. Thinking mode (base Qwen3-8B, `enable_thinking=True`, 4,096 tokens, T = 0.6)

Native thinking *does* unlock partial board reading — liberties 11 % → 48 %,
legality 56 % → 94 %, capture 0 % → 18.5 % — but at ~20–40× the tokens, with
57–69 % of the rule answers still truncated at 4,096 tokens, and **no gain on
the move task** (core 0.436 vs 0.414; 1,900 tokens per move). Reading: the
ability to count liberties is latent in Qwen3-8B as a slow, verbose procedure;
the 88-token non-thinking REASONING cannot carry it, and a 4k-token thinking
budget inside GRPO (16 generations × 128 per step) would multiply step time by
~20–40×. The efficient route is to *distil* the procedure into a compact
structured block (groups → liberties → atari → candidates) by SFT, then verify
it with the rules engine during RL.

## 4. OGS games, 2026-08-18 → 08-22 (`scratch/ogs_analysis/`)

Outcomes (gtp2ogs logs + OGS API):

| | base | v4 | v5c |
|---|---|---|---|
| games | 65 | 54 | 207 |
| W / L | 2 / 63 | 6 / 48 | 50 / 157 |
| bot resigned (GnuGo vote) | 94 % | 76 % | 65 % |
| "wins" that were opponent no-shows (≤ 5 moves) | 2 | 1 | 35 |
| substantive wins | 0 | 5 (4 timeouts) | 15 (5 scored: two vs 23–25k by +5.5/+4.5, three whole-board vs 8–14k who let everything die) |
| opponent median rank | 23k | 23k | 22.8k |

58 % of opponents are provisional accounts; 22 games were against other bots
(GM.BotMJ 1k ×17, all lost); **235 of 318 games were annulled by OGS**
(`bot_game_human_deviation_high`); all three ratings sit at the 100 floor. The
served rank cannot separate the three models and will not at this strength.

Rule-level classification of every bot move (replayed with the Board class;
"rnd" = exact expectation of a uniform random legal move on the same positions;
"human" = the opponents):

| per legal move | base | rnd | v4 | rnd | v5c | rnd | human |
|---|---|---|---|---|---|---|---|
| missed an available capture | 80 % | 96 % | 88 % | 93 % | 84 % | 90 % | 46–58 % |
| ignored own group in atari (savable) | 85 % | 97 % | 97 % | 98 % | 91 % | 96 % | 56–72 % |
| …and it was captured next move | 35 % | | 28 % | | 27 % | | 8–17 % |
| self-atari (no capture) | 14.4 % | 4.2 % | 9.2 % | 7.3 % | 9.7 % | 7.4 % | 1–2 % |
| move inside own territory | 2.4 % | 0.3 % | 2.8 % | 2.0 % | 4.6 % | 1.9 % | 3.4 % |
| first-line moves | 47 % | 45 % | 16 % | 59 % | 13 % | 60 % | 27–33 % |

Readings: the fine-tuned bots capture ~1.5× more often than random and save
their own atari groups barely more often than random (v4 ≈ random, p = 0.4);
self-atari 1.3× random; own-territory/eye fills 2–8× random (humans 0.15–0.3×).
v4 → v5c significant: ignored-own-atari 96.8 → 90.7 % (p = 2e-5), capturing
moves 1.0 → 3.1 % (p = 4e-6); own-territory moves got *worse* 2.8 → 4.6 %.
Base's 47 % first-line rate is a list-position artefact: 49 % of base moves are
one of the first three entries of the "Valid empty coordinates" list.

Opening collapse: v5c opens D4 as Black in 117/117 games; v4 31/31.

"X is not in the list of valid coordinates": 473 such claims by v5c, **470 false**
(X was in the list); 6.1 % of v5c moves carried one. Not a guard artefact (the
guard never edits the prompt; samples are independent) — a learned template.

Guards in effect on OGS (verified in `llm_gtp.py` / `config/ogs/bot-common.json5`):
own board with capture/suicide/ko legality; `--valid-list legal` (prompt list
excludes suicide/ko points — a deviation from the training prompt);
8 samples → first legal, ≤ 2 requests, then forced pass; `--eye-guard atari`
(refuse an own-true-eye fill that leaves ≤ 1 liberty); GnuGo L10 ending bot
votes pass/resign after 35 % of the board, 3 votes → resign, and **also
overrode 27/19/26 engine moves with passes**; T = 0.6 / top_p 0.95 (training
sampled at 1.15); `<think>` stripped. Guard activity: v5c eye-guard hits
707 samples over 60 moves (50 of them insisting on one coordinate), 37 forced
passes, all at move ≥ 64.

Opponent chat: **none captured**. `log_game_chat`/`--chat main` only reached
the running processes at the 2026-08-21 23:31 restart; 12 games followed, no
human typed anything. Feedback typed in the earlier 314 games is unrecoverable.

## 5. Literature (three research passes, ~200 fetches; notes in `scratch/research_*/`)

### 5a. RL cannot install rules the base cannot already execute

- Yue et al. 2025 (arXiv 2504.13837), Invisible Leash (2507.14843), RL's Razor
  (2509.04259), "RL squeezes, SFT expands" (2509.21128): RLVR re-weights
  within the base model's support; support expansion is small and slow and
  happens on tasks the base is already partly competent at.
- **Hwang et al. 2025 (arXiv 2507.00726)** — the closest replica of our setup:
  Qwen2.5-7B, GRPO, dense engine reward (Stockfish-distilled action values),
  19k chess puzzles. Plateau at 25–30 %; **0.0 % board-state prediction** for
  every model; SFT on 1k o3 traces did not lift the plateau. "RL cannot
  overcome impoverished domain knowledge."
- **Tang et al. 2026 (arXiv 2603.20510)**: "neither direct RLVR nor SFT followed
  by RLVR yields meaningful improvements" until 39.6k engine-PV-grounded CoT
  examples were written (full-FT SFT 40.9 % → RL 48.1 %; 178 tokens/solution).
- **LoGos (arXiv 2601.16447, NeurIPS 2025)**: Qwen2.5-7B/32B-Base, 19×19;
  cold-start SFT on **10M KataGo-annotated positions with a fixed 4-step
  template** (no LLM-written text), then GRPO (tiered reward 1/0.8/0.6/0.4 by
  KataGo rank + winrate-prediction error + opportunity cost; 8,192-token CoT).
  88 % top-move agreement (> HumanSL-9d). Ablations: RL without Go cold start
  stays **below 67 % (= HumanSL-18k)**; SFT on bare position→move (no template)
  caps RL at **< 50 %**; R1-style long-CoT models had a *lower* ceiling.
- **Xiangqi-R1 (2507.12215)**: legal@1 0.012 → 0.922 from SFT on 5.1M
  board→legal-move pairs; GRPO then 0.952.
- **ChessArena / Qwen3-8B-Chess (2509.24239)**: SFT-1 rules → SFT-2 filtered
  traces → GRPO (format 0.1 + legal 0.3 + top-move 0.6, discrete). Omitting
  SFT-1 → "failed to generate valid rollouts"; a **continuous
  `1 − rank/|legal|` reward "performs poorly, significantly trailing" the
  discrete one** (our R_rank is exactly that).
- **Mastermind-Go (ICLR 2025, 2503.13980)**: LLaMA-2-7B, SFT only; Task 1 =
  next-state prediction (s, a → s′, "to ensure the model grasps capturing"),
  150k examples, 0 % → 99.4 %; Task 2 KataGo ownership/score; Task 4 decision.
- MAV (DeepMind, 2412.12119): state tracking + legal moves + values learned by
  SL first (near-perfect), search on top. Searchless chess (2402.04494): 15B
  Stockfish-labelled pairs → GM level, no RL.

### 5b. Every non-LLM Go learner got liberties for free

- AlphaGo SL net input: 48 planes incl. **liberties 1..8+, capture size,
  self-atari size, liberties-after-move, ladder capture/escape, sensibleness**;
  29.4M KGS positions; the liberty/tactical planes added +0 accuracy but
  +20 pts playing strength vs full net. RL stage: 1.28M self-play games.
- AlphaGo Zero: raw stones, but 4.9M search-guided games (1,600 sims/move) and
  the rules engine supplies legality/termination; concept order: captures at
  3 h, life-and-death at 19 h, ladders last.
- KataGo input: stones with 1/2/3 liberties, ko illegality, ladder flags,
  **pass-alive areas**; auxiliary ownership/score targets give 1.65× training
  efficiency; ~0.4M games to "strong amateur" on a single GPU.
- GnuGo/Pachi: liberty counting, capture/escape and atari heuristics are
  hard-coded primitives (Pachi: −563…−949 Elo without the capture heuristic).
- Othello-GPT / chess-GPT: board-state tracking emerges from 10^7 games of
  dense next-token supervision; 140k real games still left 5 % illegal moves.

### 5c. Thinking mode / CoT

ChessQA: thinking +14.7 pp at 7× tokens for frontier models. But DeepSeek-R1
scores 17.6 % on KataGo-Bench vs 34.3 % for non-thinking Claude 3.7; LoGos
found R1-distilled models had a lower RL ceiling; Tang et al. peak at 178
tokens. What worked everywhere was *structured short reasoning over
engine-derived facts*, not generic long CoT.

### 5d. Capacity / budget

LoRA Without Regret (Thinking Machines): rank-1 LoRA matches full FT for
policy-gradient RL; LoRA learns less for *knowledge* (2405.09673; Tang et al.
full FT > LoRA for the SFT stage). 48k prompts × 16 samples is not a small RL
budget (Qwen3 reasoning RL: 3,995 prompts / 170 steps) — the content, not the
count, is the problem.

## 6. Infrastructure facts checked this session

- KataGo 1.16.4 (CUDA) runs inside the `exp05` container: 40 random 9×9
  positions at 50 visits in 6.2 s including startup (≈ 20+ positions/s steady)
  → 10^5 labelled positions ≈ 1.5 h, 10^6 ≈ 14 h on this GPU.
- vLLM serving of base + both LoRAs: ~1,200 generated tokens/s at 16 concurrent
  sequences (`serve_llm.sh`, GPU_MEM_UTIL 0.30 → 28.8 GB).
- The GitHub repo is public (6 stars, issues enabled, 0 open); `gh` is not
  installed on the server.

## 7. v6 baseline table (measured 2026-08-23 with the `src/eval` package)

The three tools of ADR 0007 Stage 0, run on the three checkpoints that exist
today. These are the numbers every v6 stage is measured against; the exit gates
are in the ADR. Raw per-question and per-game records: `docs/eval/`.

### 7a. Rule probe (`src/eval/rule_probe.py`, 200 questions per task, seed 7,
greedy, 512-token budget, held-out positions)

| task | n | base | v4 ckpt-5000 | v5c ckpt-5000 | v6 gate |
|---|---|---|---|---|---|
| liberties | 200 | 0.110 | 0.115 | 0.110 | ≥ 0.95 |
| atari_list | 200 | 0.225 | 0.115 | 0.360 | ≥ 0.90 |
| capture | 81 | 0.025 | 0.000 | 0.000 | — |
| legality | 200 | 0.525 | 0.475 | 0.470 | — |
| legal_moves | 200 | 0.000 / F1 0.134 | 0.000 / F1 0.319 | 0.000 / F1 0.199 | F1 ≥ 0.98 |
| next_state | 200 | 0.300 | 0.100 | 0.165 | ≥ 0.99 |
| **mean accuracy** | | **0.198** | **0.134** | **0.184** | ≥ 0.95 |

### 7b. KataGo top-k on the 502 held-out positions (`src/eval/topk_eval.py`,
v5 prompt, greedy)

| model | top-1 | top-3 | top-10 | legal | v5 core | PASS rate | mean tokens |
|---|---|---|---|---|---|---|---|
| base | 0.026 | 0.070 | 0.237 | 0.966 | 0.378 | 0.00 | 89 |
| v4 ckpt-5000 | 0.052 | 0.143 | 0.470 | 0.996 | 0.538 | 0.00 | 46 |
| v5c ckpt-5000 | 0.046 | 0.151 | 0.472 | 0.992 | 0.540 | 0.00 | 82 |
| **v6 target (after Stage 3)** | **≥ 0.30** | **≥ 0.55** | | 1.00 | | | |

### 7c. Ladder (`src/eval/ladder.py`, 50 games each, komi 7, colours alternated,
one sample per move, GnuGo referee under Chinese rules)

| model | vs random | vs GnuGo L1 | vs GnuGo L10 | forced passes (all 150 games) |
|---|---|---|---|---|
| base | 0.12 (6/50) | 0.00 (0/50) | 0.00 (0/50) | 1063 |
| v4 ckpt-5000 | 0.51 (25/50, 1 jigo) | 0.00 (0/50) | 0.00 (0/50) | 767 |
| v5c ckpt-5000 | 0.56 (28/50) | 0.00 (0/50) | 0.00 (0/50) | 526 |
| **v6 criterion** | **≥ 0.90** | **≥ 0.50** | | |

The first strength measurement the project has ever had that is external to the
reward. Two readings:

- **Training did make the bots stronger against a random opponent** — 12 % →
  51 % → 56 % — and the mechanism is visible in the same records: forced passes
  over 150 games fall 1,063 → 767 → 526, i.e. the model produces a legal move
  from a single sample more often. That is legality, not Go.
- **No checkpoint has ever beaten GNU Go level 1.** 0 wins in 50 games, three
  times over, against the weakest setting of a 25-year-old classical engine.
  The v5 core reward moved 0.485 → 0.522 while this number stayed at zero,
  which is what ADR 0007 is a response to.

Settings: one sample per move (`--n-samples 1`), so this measures the policy
itself rather than "resample until legal"; the OGS bots used eight. The
own-eye guard (`--eye-guard atari`) and the legal-move list are the same ones
the OGS bots ran with.

## 8. exp06a — rules SFT (W&B `ca2953c3`, finished 2026-08-24)

18,890 steps (2 epochs over 302,210 examples), 28.4 GPU-hours, LoRA r=128 on
all seven projections (349M trainable, 4.09 % of the model). Training loss
8.01 → 0.012, token accuracy 0.21 → 0.99.

### 8a. A probe set that was not actually held out

The first run of the probe reported 1.00 on five of six tasks. That number is
contaminated and is not the gate. `data/eval_positions_v5.jsonl` holds 502
*identity records of the human corpus*, and the whole human corpus (16,875
records) went into the v6 position pool — so **398 rules-SFT training
examples were built from those very boards**. The id formats differ
(`…_pos11_aug0` in the v5 split, `…_pos11` after the reconstruction), which
is why the first leakage check came back clean.

The gate below is measured on `data/eval_positions_v6.jsonl`: 2,397 positions
from 232 games held out of the entire v6 pipeline. Rules-SFT training
examples built from those boards: 0. From the same games: 0.

### 8b. Exit gate (200 questions per task, seed 7, greedy, held-out v6 positions)

| task | base | v5c | **exp06a** | gate | |
|---|---|---|---|---|---|
| liberties | 0.110 | 0.110 | **0.960** | ≥ 0.95 | ✅ |
| atari_list | 0.225 | 0.360 | **0.985** | ≥ 0.90 | ✅ |
| capture | 0.025 | 0.000 | **1.000** | — |  |
| legality | 0.525 | 0.470 | **1.000** | — |  |
| legal_moves | 0.000 / F1 0.134 | 0.000 / F1 0.199 | **0.945 / F1 0.999** | F1 ≥ 0.98 | ✅ |
| next_state | 0.300 | 0.165 | **1.000** | ≥ 0.99 | ✅ |
| **mean accuracy** | 0.198 | 0.184 | **0.982** | ≥ 0.95 (generation criterion) | ✅ |

**All four exit gates pass.** Base and v5c are measured on the v5 split and
exp06a on the v6 split; the two sets are drawn from different position pools,
so the comparison is between "a model that cannot read a board" and "a model
that can", not a like-for-like delta.

Answers are short and never truncated: 5–7 completion tokens for the counting
and yes/no tasks, 138 for the full legal-move list, 111 for a next board
state. Native thinking stays off; the procedure is compiled into the weights
rather than spent on tokens (contrast §3b: the base model reaches 48 % on
liberties only with a 4,096-token thinking budget, and 57 % of those answers
are still truncated).

## 9. exp06b — play SFT (W&B `dd9e6686`, finished 2026-08-25)

3,676 steps (1 epoch over 117,603 templated positions), 9.6 GPU-hours,
continuing exp06a's r=128 adapter. Training loss 2.80 → (see W&B); the run
starts an order of magnitude below exp06a's 8.01 because the model already
reads the board and only has to learn the answer shape.

### 9a. Stage 2 exit gate (held-out v6 split, 2,397 positions / 50 games)

| gate | required | measured | |
|---|---|---|---|
| KataGo top-1 | ≥ 0.25 | **0.356** | ✅ |
| KataGo top-3 | ≥ 0.50 | **0.611** | ✅ |
| legal moves | 1.00 | **1.000** | ✅ |
| PASS on terminal positions | ≥ 0.90 | **0.504** (63/125) | ❌ |
| win rate vs the random bot | ≥ 0.80 | **1.00** (50/50) | ✅ |

Also measured: top-10 0.891, v5 core reward 0.655 (base 0.378, v5c 0.540 — a
different prompt and split, quoted only for orientation), 178 completion
tokens on average, 0 truncated, 0 unparseable answers in 2,397.

### 9b. Ladder — the criterion for the whole generation, reached before GRPO

| opponent | base | v4 | v5c | **exp06b** | criterion |
|---|---|---|---|---|---|
| random | 0.12 | 0.51 | 0.56 | **1.00** (50/50) | ≥ 0.90 ✅ |
| GnuGo L1 | 0.00 | 0.00 | 0.00 | **0.28** (12 wins, 4 jigo) | ≥ 0.50 ❌ |
| GnuGo L10 | 0.00 | 0.00 | 0.00 | **0.17** (8 wins, 1 jigo) | — |

**Zero illegal moves and zero forced passes in 150 games** (base needed 1,063
forced passes over the same 150, v5c 526). Every game ended in two passes
except one GnuGo L10 game that GnuGo resigned. The first wins against a
classical engine this project has ever recorded.

### 9c. The rule probe collapses; board perception does not

| task | exp06a | exp06b | truncated (exp06b) |
|---|---|---|---|
| liberties | 0.960 | 0.865 | 17/200 |
| atari_list | 0.985 | 0.305 | 30/200 |
| capture | 1.000 | 0.760 | 0/200 |
| legality | 1.000 | 0.950 | 1/200 |
| legal_moves (F1) | 0.999 | 0.400 | 168/200 |
| next_state | 1.000 | 0.900 | 82/200 |
| **mean accuracy** | **0.982** | **0.630** | |

This reads like catastrophic forgetting, and on the same completions it is
not. Scoring exp06b's *play* answers on all 2,397 held-out positions with
the engine verifier that the v6 reward uses:

| claim | value |
|---|---|
| completions with every field present | **1.000** |
| GROUPS precision (named group exists with the stated liberty count) | **0.995** |
| completions whose GROUPS block is perfect | **0.968** |
| THREATS names exactly the groups in atari | **0.989** |

The model still reads the board; what one epoch of play data overwrote is the
*referee answer format* — 168 of 200 legal-move answers now run past the
512-token budget instead of emitting a list. Perception is intact in the form
the v6 reward can check, which is the form exp06c needs.

### 9d. Why the PASS gate missed

"Terminal" is defined as "PASS is KataGo's top move by policy". On the 125
such held-out positions the margin between the pass policy and the best real
move has median 0.187, and **68 of 125 are decided by less than 0.20** (11 by
less than 0.05). The model's PASS accuracy tracks that margin exactly:

| pass-policy margin over the best real move | positions | PASS chosen |
|---|---|---|
| < 0.05 | 11 | 0.182 |
| 0.05 – 0.20 | 57 | 0.368 |
| ≥ 0.20 | 57 | **0.702** |
| all | 125 | 0.504 |

So half the gate is measured on positions where the label itself is marginal at
100 visits — but even on the unambiguous ones the model passes only 70 % of the
time, so this is a real weakness, not only label noise. In play it does not
strand the engine: all 150 ladder games ended in two passes, with the model
passing 1.1 times per game against the random bot and 6.2 against GnuGo.

**Decision (2026-08-25):** proceed to exp06c rather than retrain. The move-tier
reward pays the full 0.6 for PASS exactly when PASS is KataGo's top move and
0.24 for any other legal move, so GRPO has direct gradient on this; retraining
Stage 2 on a terminal-heavy mix would mean a second epoch of Go data, which is
what LoGos measured to lower the RL ceiling.


## 10. exp06c — GRPO, and why it produced nothing (W&B `b9993420`, `e19f3e34`)

Stage 3 ran twice for a combined ~140 GPU-hours and did not beat Stage 2 on any
measurement outside its own reward. The full argument is ADR 0007 Amendment 1;
this section is the numbers behind it.

### 10a. Two aborted launches before run 1

| W&B | what happened |
|---|---|
| `62cc1ec1` | OOM at startup — the previous job still held ~70 GB. The restart wrapper's fast-failure guard stopped it after 2 × 35 s |
| `34d4154e` | `entropy_target: 0.5`, inherited from ADR 0006, abandoned at step 500 |

The second is the instructive one. 0.5 was calibrated against exp04's free-form
`REASONING` prose at temperature 1.15. A v6 completion is an engine-derived
template at temperature 1.0 whose natural entropy is **~0.10**, and most of its
fields have exactly one correct value. The controller hit its coefficient
ceiling of 1.0 by step 210 and dragged entropy to 0.51 by step 410, taking the
policy with it:

| step | reward | move tier | format | legality | entropy | entropy_coef |
|---|---|---|---|---|---|---|
| 10 | 0.936 | 0.437 | 0.100 | 0.300 | 0.102 | 0.038 |
| 210 | 0.930 | 0.431 | 0.100 | 0.299 | 0.127 | **1.000 (ceiling)** |
| 410 | 0.836 | 0.369 | 0.092 | 0.276 | **0.512** | 0.977 |
| 500 | 0.851 | 0.371 | 0.096 | 0.285 | 0.536 | 0.987 |

On the held-out set at step 500 the legal-move rate had fallen **1.000 → 0.335**
and top-1 **0.356 → 0.155**. The reward curve's apparent "recovery" after step
410 was the controller stopping once it reached target, not the policy
recovering. Entropy targets are not portable across output formats: calibrate
against the measured natural entropy of the completion you are actually
training. Run 1 used 0.12, and the controller behaved — coefficient rose to
0.80 by step 210, then fell back to 0.000 by step 490 with entropy stable at
0.10–0.13.

### 10b. Run 1 (`b9993420`) — stopped at 2,776 / 4,000

| step | 10 | 1,010 | 1,610 | 2,210 | 2,680 |
|---|---|---|---|---|---|
| train move tier | 0.4388 | 0.4416 | 0.4691 | 0.4826 | 0.4899 |
| `frac_reward_zero_std` | 0.025 | 0.033 | 0.125 | 0.258 | **0.325** |
| `dapo/live_group_frac` | 1.00 | 0.96 | 0.875 | 0.742 | **0.675** |

Held-out, n = 200 per eval (stderr ± 0.034): top-1 0.375 / 0.365 / 0.360 /
0.360 / 0.355 at steps 500–2,500; legal 1.000 throughout. Training reward rose
+0.05 and none of it reached the held-out set. The ADR stop rule (4 flat evals)
was satisfied at step 2,000.

### 10c. Run 2 (`e19f3e34`) — 4,000 steps, and the same result

Run 2 changed the four things run 1's diagnosis implicated, each for a reason
visible in run 1's logs:

| knob | run 1 | run 2 | why |
|---|---|---|---|
| move-tier tail | flat 0.4 for rank > 10 | ramp `0.4·(n_legal−rank)/(n_legal−10)` | a median position has 45 legal moves and 12 searched, so ~3/4 of the move space had no gradient. Measured on 6,000 run-1 rollouts: 11.4 % of samples landed there |
| temperature | 1.0 | 1.15 | entropy 0.117 — the model never sampled the right move where its mode was wrong |
| learning rate | 2e-6 | 3e-6 | `clip_ratio/region_mean` ≈ 9e-5: the trust region never engaged |
| DAPO oversample | 1.5 | 2.0 | `live_group_frac` 0.675 leaves 1.5 with no margin (1/0.675 = 1.48) |

All four behaved as intended. Training reward rose again — tier 0.413 → 0.482 —
and `frac_reward_zero_std` rose with it, 0 → **0.4875**, with
`live_group_frac` down to 0.5125. Format (0.100), legality (0.300) and process
(0.0998) stayed at ceiling; IS ratio 0.9988; no crash in 72 h.

Held-out, n = 400 per eval (stderr ± 0.024), 8 evals from step 500 to 4,000:
top-1 0.373 / 0.383 / 0.363 / 0.363 / 0.370 / 0.363 / 0.375 / 0.368. Flat.

### 10d. Final comparison, exp06b vs exp06c2

Top-k on the full v6 held-out split (2,397 positions, v6 prompt, greedy). At
this n the standard error is ±0.010, so a real gain of 0.02 would have shown:

| | exp06b | exp06c2 | delta | |
|---|---|---|---|---|
| top-1 | 0.3559 | 0.3517 | −0.0042 | z = −0.30 |
| top-3 | 0.6112 | 0.6212 | +0.0100 | z = +0.71 |
| top-10 | 0.8911 | 0.8936 | +0.0025 | |
| legal | 1.0000 | 1.0000 | 0.0000 | |
| v5 core | 0.6555 | 0.6588 | +0.0033 | |
| PASS rate | 0.0375 | 0.0480 | +0.0105 | |
| `terminal_pass_acc` (n=125) | 0.504 | 0.560 | +0.056 | z = +1.25 |

Ladder, 50 games per rung, same settings as §7c, Wilson 95 % intervals:

| | exp06b | exp06c2 | |
|---|---|---|---|
| vs random | 1.000 [0.93, 1.00] | 1.000 [0.93, 1.00] | z = 0.00 |
| vs GnuGo L1 | 0.280 [0.17, 0.42] | 0.220 [0.13, 0.35] | z = −0.69 |
| vs GnuGo L10 | 0.170 [0.09, 0.30] | 0.280 [0.17, 0.42] | z = +1.32 |
| illegal moves, 50 games vs random | 0 | 1 | |

Rule probe, 200 questions per task, held-out v6 positions:

| task | exp06b | exp06c2 |
|---|---|---|
| next_state | 0.900 | 0.890 |
| liberties | 0.865 | 0.865 |
| legality | 0.945 | 0.945 |
| capture | 0.760 | 0.755 |
| atari_list | 0.305 | 0.310 |
| legal_moves (F1) | 0.4002 | 0.3959 |
| **mean accuracy** | **0.630** | **0.627** |

Three instruments — greedy agreement with KataGo on 2,397 positions, 150
refereed games, and 1,200 rules questions — none of which can see the training
reward, and all three flat. The GnuGo rungs even moved in opposite directions.

### 10e. What the training reward was actually measuring

`frac_reward_zero_std` is the tell. It rose monotonically in both runs, to 0.33
and 0.49, while `dapo/live_group_frac` fell to 0.675 and 0.51 — by the end of
run 2, half of every batch was groups whose 16 samples all scored identically
and therefore contributed no gradient. A run-1 rollout sample of 6,000
completions shows where the mass sits: rank 1 **40.0 %**, ranks 2–3 24.7 %,
ranks 4–10 23.9 %, beyond 10 11.4 %, illegal 0.1 %. Batches whose groups had
degenerated scored a *higher* mean tier (0.508) than batches that had not
(0.458) — the degenerate groups are mostly "all 16 samples agree, and they are
right", or "all 16 agree on the same second-best move".

That second case is the trap. When 16 of 16 samples pick KataGo's #2, the group
has zero variance, GRPO sees no gradient, and the policy never learns that #1
existed — while expected reward under sampling still rises as probability mass
concentrates on #2. Training reward goes up; the greedy argmax, which is what
top-k and the ladder measure, does not move. That is sharpening, not learning,
and it is what 140 GPU-hours bought.

The cheap check that would have caught it in about two hours, before the first
run: sample k completions per held-out position at the training temperature and
measure pass@k against the reward's top tier. If pass@k is barely above pass@1,
there is nothing for GRPO to find. It is now the first item of the Stage 3
pre-flight in ADR 0007 Amendment 1.
