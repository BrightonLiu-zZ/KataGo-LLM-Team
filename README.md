# KataGo × LLM: teaching Qwen3-8B to play 9×9 Go

[Model](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v6b) ·
[LoRA adapters](https://huggingface.co/brightonliuzZ/grpo-go-checkpoints) ·
[Play against it](docs/DEPLOYMENT.md) ·
[All measurements](docs/EXP06-EVIDENCE.md)

[KataGo](https://github.com/lightvector/KataGo) plays Go far better than any
human, but it only tells you where to play, not why. This project fine-tunes a
language model, Qwen3-8B, to pick a move and say what it sees on the board. The idea
came from beginners at my university Go club, who wanted the reason and not only the
move. KataGo is the teacher during training and is not used during play.

**Two rounds of supervised fine-tuning, first the rules and then KataGo's moves,
gave the project its first wins against a classical Go engine and no illegal moves
in 150 test games.** In the same tests, reinforcement learning alone never beat that
engine, and adding it afterwards brought no measurable gain.

| 50 games per opponent | Qwen3-8B, untuned | Reinforcement learning only (v5) | Rules, then moves (v6, released) |
|---|---|---|---|
| Random legal moves | 6 wins | 28 wins | **50 wins** |
| GNU Go, level 1 | 0 wins | 0 wins | **12 wins, 4 draws** |
| GNU Go, level 10 | 0 wins | 0 wins | **8 wins, 1 draw** |
| Turns with no playable move | 1,063 of 9,213 | 526 of 9,199 | **0 of 6,368** |

GNU Go is a classical, hand-written Go program. Every model saw the list of legal
moves in its prompt and gave one answer per turn, with no retries. If the answer was
illegal, unreadable or would have doomed its own group, the turn became a pass.

https://github.com/user-attachments/assets/441f4623-8106-4288-a5b3-990be05d6aae

*What a game against the model looks like, in the Lizzie board program.*

## What the model writes

This is a real answer from the released model on a test position. The model plays White,
drawn as `O`.

```text
   A B C D E F G H J
 6 . . . . . X . . .
 5 . . . . . . . . .
 4 . . . O O X . . .        (rows 7 to 9 and 1 to 2 are empty)
 3 . . . . X O X . .

GROUPS: B{E3}=2 W{F3}=1 B{G3}=3 W{D4,E4}=4 B{F4}=2 B{F6}=4
THREATS: W{F3} in atari -> escape at F2
CANDIDATES: F2 saves W{F3} (+0.0); D3 ataris B{E3} (-0.1); F5 ataris B{F4} (-0.2)
PLAN: play F2 to save W{F3}.
MOVE: F2
```

- **GROUPS** lists connected stones and how many empty points each group touches. A
  group with none left is captured. White's F3 has one left, so it is about to be taken.
- **THREATS** names every group in that danger, called *atari*, and the way out.
- **CANDIDATES** gives up to three moves with the model's estimate of the points each gains.
- **PLAN** and **MOVE** give the choice. F2 is also KataGo's first choice here.

The format is fixed so that code can check it. On 2,397 test positions, 99.5% of the
groups the model named were real and had the stated count, and 98.9% of its THREATS
lines named exactly the right groups.

## How it was trained

Earlier versions used reinforcement learning alone. Their training scores rose and
their explanations read well, but a quiz showed they could not read the board. They
counted a group's empty neighbours correctly about 11% of the time and almost never found a
capturing move. So v6 teaches the rules first. ([Earlier versions](docs/HISTORY.md) also
covers two silent training bugs that had to be found along the way.)

```mermaid
flowchart LR
  A[Qwen3-8B] --> B["1. Rules<br/>302,210 board questions<br/>answered by a rules engine"]
  B --> C["2. Moves<br/>117,603 positions<br/>labelled by KataGo"]
  C --> D[Released model v6b]
  C -.-> E["3. GRPO<br/>no measurable gain"]
```

1. **Rules.** A Go rules engine written in Python generates questions such as "which
   groups are in atari?" and "what does the board look like after this move?". It also
   computes every answer. Quiz accuracy went from 20% to 98%.
2. **Moves.** The model learns to fill in the format above and finish with KataGo's
   preferred move. It now picks KataGo's first choice 35.6% of the time and one of
   its top three 61.1% of the time.

Both stages train one LoRA adapter (rank 128) with Hugging Face TRL on a single GPU,
38 GPU hours in total. Reasons and rejected options are in
[ADR 0007](docs/adr/0007-sft-first-v6-rules-then-play-then-grpo.md).

## What reinforcement learning added

After stage 2, I ran GRPO twice with different settings, about 140 GPU hours. GRPO
samples several answers per position and rewards the better ones. The training reward
rose, but nothing outside it moved.

| | Before GRPO (v6b) | After GRPO (v6c2) |
|---|---|---|
| Training reward for move quality | 0.413 at the start | 0.482 at the end |
| Picks KataGo's first choice, 2,397 positions | 35.6% | 35.2% |
| Score vs GNU Go level 1, 50 games | 0.28 | 0.22 |
| Score vs GNU Go level 10, 50 games | 0.17 | 0.28 |

A draw counts as half a win. With 50 games, both GNU Go differences are within chance.

By the end, in about half of the positions all 16 sampled answers earned the same
reward, which leaves GRPO nothing to learn from. The model had become more certain of
moves it already preferred. The lesson is to sample several answers per position
before a long run and check whether the best move ever appears. That takes about two
hours. Details are in
[ADR 0007, Amendment 1](docs/adr/0007-sft-first-v6-rules-then-play-then-grpo.md#amendment-1--stage-3-grpo-produced-no-measurable-gain-2026-09-20).

## How it was evaluated

None of these checks can see the training reward.

- **Board quiz** ([`rule_probe.py`](src/eval/rule_probe.py)): six kinds of rules
  question, 200 each, graded by the rules engine.
- **Agreement with KataGo** ([`topk_eval.py`](src/eval/topk_eval.py)): how often the
  model's move is KataGo's first choice, or in its top 3 or top 10.
- **Full games** ([`ladder.py`](src/eval/ladder.py)): 50 games against each of three
  opponents, colours alternated, 7 points of compensation for White, scored by GNU Go.

The test positions for v6 come from games kept out of all v6 training data. An
earlier test set turned out to overlap with it, so I rebuilt the set and measured again.

## Limits

- **It is not a strong player.** It loses most games to GNU Go, and the goal of
  scoring 50% against level 1 was not met.
- **Nobody has tested whether the explanations help a learner.** Only their facts
  about groups and threats have been checked.
- **Stage 2 cost some quiz ability.** The released model scores 63% on the board quiz,
  down from 98% after stage 1. Many of its answers no longer follow the quiz format and
  run out of space. Inside its own format it still reads the board correctly, as shown above.
- **It often misses the end of the game.** Where KataGo would pass, it passes about half the time.
- **Baselines are not perfectly matched.** The quiz scores for the untuned model come from
  an older test set, so the 20% to 98% gain is approximate.

## Use it

**Play.** [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) explains how to run the 4-bit model on a
Windows PC with an 8 GB GPU. A small C++ program connects the Lizzie board to the
local model server. The results above come from the full-precision weights. The 4-bit
file has only had a short check, described on that page.

**Reproduce.** The v6 training data is not published. The scripts that generate it are in
[`src/data_acquiring/`](src/data_acquiring/), and every setting is in
[config/exp06.yaml](config/exp06.yaml). Inside the [`Dockerfile`](Dockerfile) environment:

```bash
# 1. generate positions, label them with KataGo, build the two datasets
#    gen_positions_v6.py -> katago_label.py -> gen_rules_tasks_v6.py, gen_play_sft_v6.py
# 2. train
bash src/model_training/jobctl.sh start sft-rules    # stage 1
bash src/model_training/jobctl.sh start sft-play     # stage 2
python src/model_training/merge_sft_v6.py            # fold the adapter into the weights
```

[CLAUDE.md](CLAUDE.md#training) has the full command lines and the problems met on the way.

**Download.**

| Hugging Face repo | Contents |
|---|---|
| [qwen3-8b-go-v6b](https://huggingface.co/brightonliuzZ/qwen3-8b-go-v6b) | Released model, 4-bit GGUF |
| [grpo-go-checkpoints](https://huggingface.co/brightonliuzZ/grpo-go-checkpoints) | LoRA adapters: `v6a` (after stage 1), `v6b` (released), `v6c2` (after GRPO), and v1 to v5 |
| [katago-grpo-datasets](https://huggingface.co/datasets/brightonliuzZ/katago-grpo-datasets) | Training data from v3 |

**Read more.** [Earlier versions](docs/HISTORY.md) ·
[Design decisions](docs/adr/) · [Glossary](CONTEXT.md)

## License and credits

Code is released under [Apache 2.0](LICENSE). The project builds on
[KataGo](https://github.com/lightvector/KataGo) ([paper](https://arxiv.org/abs/1902.10565)),
[Qwen3](https://huggingface.co/Qwen/Qwen3-8B),
[TRL](https://github.com/huggingface/trl),
GRPO from [DeepSeekMath](https://arxiv.org/abs/2402.03300),
[GNU Go](https://www.gnu.org/software/gnugo/) and
[Lizzie](https://github.com/featurecat/lizzie).
