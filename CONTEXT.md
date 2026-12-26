# KataGo-LLM Team

Teaching a large language model to play 9×9 Go with KataGo as the teacher, then
shipping the result to a consumer GPU so it can be played against in a normal Go
GUI. Generations up to v5 trained by reinforcement learning alone; v6 teaches the
rules and KataGo's moves by supervised fine-tuning first.

This file is a glossary and nothing else. Operational instructions live in
[CLAUDE.md](./CLAUDE.md); the record of past decisions lives in
[docs/adr/](./docs/adr/).

## Language

### The game

**Coordinate**:
A single intersection on the 9×9 board, written as a column letter `A`–`J`
(the letter `I` is skipped) followed by a row number `1`–`9`, row 1 at the
bottom. Example: `D4`. The one non-coordinate move is `PASS`.
_Avoid_: point, vertex, position, square

**Position**:
One board state from one real game, together with whose turn it is. A position
is the unit the model is asked to reason about and the unit a training record
describes.
_Avoid_: board, state, sample

**Valid empty coordinates**:
The list of coordinates that are unoccupied in a given position. It is rendered
into the prompt because the model is required to choose from it; a move outside
this list is illegal by construction.
_Avoid_: legal moves, candidate moves, available moves

### The teacher

**KataGo**:
The open-source superhuman Go engine used as the teacher. It is never trained
here — it is queried offline to label positions, and it is the reference the
reward function is derived from.

**KataGo evals** (`katago_evals`):
A map from coordinate to the three numbers KataGo reports for playing there:
`policy`, `winrate`, and `scoreLead`. `policy` is present for every evaluated
coordinate; `winrate` and `scoreLead` are present for roughly 78% of them.
_Avoid_: labels, annotations, scores

**Policy prior** (`policy`):
KataGo's raw prior probability of playing a given coordinate, in `[0, 1]`. It is
the densest signal in the dataset, which is why it survives in every reward
version.
_Avoid_: probability, confidence

**Score lead** (`scoreLead`):
KataGo's expected final point margin for the player to move, after playing a
given coordinate. Negative means losing points relative to the current position.
_Avoid_: score, margin, komi-adjusted score

**Root winrate** (`root_winrate`):
KataGo's winrate for the player to move in the position *before* any candidate
move is played. It measures how decided the game already is, and it is what the
v4 reward uses to decide how much to trust each signal.
_Avoid_: base winrate, position winrate

**Lopsided position**:
A position whose `root_winrate` is above 0.95 or below 0.05 — one side has
already effectively won. Such positions dominate the raw corpus and carry almost
no learning signal, so the v4 dataset downsamples them to 30%.
_Avoid_: decided position, blowout, saturated position

### The data pipeline

**Augmentation**:
Expanding one source position into 16 by applying the 8 symmetries of the square
(the D4 group) and swapping the two players' colours. Coordinates inside
`katago_evals` and inside the prompt are transformed with the board; the
`original_id` gains an `_aug<op>` and optional `_inv` suffix that identifies
which transform produced it.
_Avoid_: expansion, replication, symmetry sampling

**Identity record**:
The augmented record whose `original_id` ends in `_aug0` with no `_inv` — the
un-transformed one. Selecting these recovers the pre-augmentation dataset, which
is how `training_data_quality_filtered_v3.jsonl` was rebuilt after the incident.

**Quality cut**:
The filter that drops positions from the opening — anything with a move number
below 4, parsed from the `_pos<N>` suffix of `original_id`. It is the only
filtering step between the raw KataGo output and augmentation.
_Avoid_: cleaning, curation, quality filter

### Training

**Dataset generation** (v1 / v3 / v4 / v5):
A numbered iteration of the whole stack — dataset schema, reward function and
training script move together, so "v4" always means all three at once
(`training_data_v4.jsonl` + `train_grpo_v4.py` + the v4 reward). v2 exists only
as a checkpoint; there is no v2 dataset or script.
_Avoid_: version, revision, run

**Experiment** (exp01 … exp05):
One actual training run, numbered in launch order, as distinct from the
generation of the stack it ran. exp01 = W&B `hardy-river-3` (v1),
exp02 = `true-darkness-4` (v3, died at step ~130 to truncation),
exp03 = `drawn-meadow-5` (v3), exp04 = `fiery-firebrand-6` (v4,
`checkpoint-5000`), exp05 = the first v5 run. A generation can have several
experiments; an experiment belongs to exactly one generation.
_Avoid_: run number, attempt, trial

**Reasoning reward**:
The v5 reward layer that scores the `REASONING:` text itself — coordinate
mention, a minimum-length window, and dissimilarity from the sibling
generations of the same prompt. Capped well below the KataGo core signal so it
can shape the prose without outbidding the move quality.
_Avoid_: CoT reward, style reward, thinking-quality reward (that is the v1 term)

**Perception block**:
The fixed, engine-checkable part of a v6 completion: `GROUPS`, `THREATS`,
`CANDIDATES`, `PLAN`, then `MOVE`. Every field is something the rules engine or
KataGo produced, so the model is asked to *state* what it sees before choosing,
and the statement can be graded. It replaces v5's free-form `REASONING:` prose,
which nothing could check.
_Avoid_: reasoning block, CoT, template, scaffold

**Process term**:
The v6 reward component that grades the perception block against the board:
every group the completion names must exist with the liberty count it claims,
and the groups it calls "in atari" must be exactly the ones that are. Bounded to
±0.1 so it shapes the statement without outbidding the move signal. A completion
that omits the block scores 0 for it — only a *claim* can be false.
_Avoid_: reasoning reward (that is v5's), format reward, consistency reward

**Move tier**:
The v6 core signal: a step function of the chosen move's rank in KataGo's
policy — full credit for the top move, 0.8 for the top three, 0.6 for the top
ten. Past the top ten it ramps down linearly by rank to 0 for the worst legal
move; exp06c run 1 paid a flat 0.4 there, which left ~3/4 of a median
position's legal moves with no gradient between them. Replaces v4/v5's
continuous percentile rank everywhere except that tail, which is v4's rank
percentile again.
_Avoid_: rank reward (that is v4's), top-k reward

**Sharpening**:
What GRPO did to the v6 policy instead of improving it: concentrating sampling
mass onto the moves the SFT model already preferred, so expected reward under
sampling rises while the greedy argmax does not move. The signature is training
reward climbing while `frac_reward_zero_std` climbs with it — by step 4,000
half the groups had identical rewards across all 16 samples. Distinguish it
from learning by measuring something outside the reward: held-out top-1 and the
ladder both stayed flat (ADR 0007 Amendment 1).
_Avoid_: overfitting (nothing was memorised — the run saw 18 % of one epoch),
collapse (the policy stayed well-formed and legal), plateau

**Dynamic sampling**:
Replacing, within a step, every prompt whose generations all earn the same
reward — such a group has zero advantage and contributes no gradient. exp05c
spent about a quarter of every batch on them. TRL has no such knob, so
`src/model_training/dapo_sampling.py` oversamples the generation batch and
keeps the groups that discriminate.
_Avoid_: resampling, filtering, DAPO (that is the paper, not the mechanism)

**Held-out split**:
The evaluation positions excluded from v5 training, chosen by source game so
that no symmetry variant of an evaluated position leaks into the training set.
"Held out by game, evaluated by identity record."
_Avoid_: test set, validation set

**Entropy collapse**:
The exp04 failure mode: token entropy and completion length fall together as
the policy narrows, groups return identical rewards, and gradients vanish. The
v5 config exists to oppose it.
_Avoid_: mode collapse, distribution collapse

**Gate reward**:
The first, non-negotiable reward component: it checks that the completion
contains a parseable `MOVE:` and that the move names an empty intersection. It
returns graded partial credit (−1 no move, −0.5 illegal or occupied, 0 legal)
rather than a pass/fail, because a binary gate gives almost no gradient early in
training.
_Avoid_: format reward, validity check, legality reward

**Rank reward**:
The v4 core signal: the chosen move's percentile by `scoreLead` among the legal
moves KataGo actually evaluated. Being rank-based rather than difference-based
means it stays informative in positions where every winrate delta is tiny.
_Avoid_: score reward, percentile reward

**Adaptive weighting**:
The v4 scheme that sets the relative weight of the policy term and the rank term
from how close `root_winrate` is to 0.5. Balanced positions lean on the rank
signal; decided positions lean on the policy prior.

**Rollout log**:
The JSONL written by the non-scoring logging reward
(`src/model_training/logs/grpo_training_rollouts_v<N>.jsonl`), one line per
generated completion. It is the only record of what the model actually said
during training and is not reconstructable after the fact.
_Avoid_: trace, sample log, generation log

### Evaluation

**Rule probe**:
A fixed set of questions about a position that the rules engine can answer
exactly — how many liberties a group has, which groups are in atari, which move
captures, whether a point is legal, the full legal-move set, and the board after
a move. 200 questions per task, one seed, held-out positions. It measures
whether the model can *read* the board, which no reward curve does: base, v4 and
v5c are all near chance on it.
_Avoid_: rules eval, board quiz, sanity check

**Ladder**:
The local strength yardstick: full games against a fixed set of opponents —
the uniform-random bot, GNU Go level 1, GNU Go level 10 — komi 7, colours
alternated, scored by a GnuGo referee under Chinese rules. It replaces OGS rank
while the bots are parked, and it is the only measurement in the project that
is external to the reward.
_Avoid_: benchmark, tournament, gauntlet

**Top-k agreement**:
The share of held-out positions where the model's move is among KataGo's k best
by policy. Reported at k = 1, 3, 10. Unlike the reward, it is comparable across
generations, because it does not depend on the reward scale (ADR 0002).
_Avoid_: accuracy, hit rate, policy match

### Deployment

**Merged model**:
Base Qwen3-8B with a LoRA adapter folded into the weights, producing a standalone
full-precision checkpoint. It exists only as an intermediate on the way to GGUF,
and as the artifact published to HuggingFace.
_Avoid_: fine-tuned model, final model

**GTP proxy**:
The C++ binary that sits between a Go GUI and the language model. It speaks GTP
to the GUI, maintains its own 9×9 board (including capture resolution, which GTP
does not report), renders that board into the exact prompt format the model was
trained on, and translates the model's `MOVE:` back into a GTP response.
_Avoid_: adapter, bridge, wrapper, shim

**Reasoning channel**:
The GTP proxy's use of stderr to surface the model's `REASONING:` text to the
GUI's console, keeping stdout strictly to the GTP protocol. `<think>` blocks are
stripped before this is written.

**Thinking mode**:
Qwen3's native chain-of-thought behaviour, which must be disabled everywhere —
`enable_thinking=False` in training and Python inference, `/no_think` plus
`chat_template_kwargs` at the LM Studio API. Left on, it consumes the token
budget before the model ever emits `MOVE:`.
_Avoid_: reasoning mode, CoT
