"""Generate the rules-SFT dataset for exp06a (ADR 0007 Stage 1).

Every example is a question the rules engine can answer exactly, asked in the
same words and graded by the same code as `src/eval/rule_probe.py` — one
definition in `src/eval/rule_tasks.py`, so the exit gate measures precisely the
format that was trained.

Eleven task types (the ADR's list): next_state, groups, liberties, atari_list,
capture, escape, legal_moves, legality, true_eye, ko, should_pass. All but
`should_pass` come from the engine alone; `should_pass` needs KataGo (pass
policy >= 0.5, or no move that gains score), so it is only built for positions
that carry labels.

    python src/data_acquiring/gen_rules_tasks_v6.py \
        --positions data/labels_v6_merged.jsonl --per-task 28000

Writes `data/sft_rules_v6.jsonl` plus the `_train` / `_eval` split, which
follows the *position* split (whole games held out — see gen_positions_v6.py),
and a stats file with per-task counts and token lengths.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Dict, Iterable, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "src", "eval"))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import board_from_row, legal_moves  # noqa: E402
from rule_tasks import SFT_TASKS, SYSTEM_RULES, build_task, grade_task  # noqa: E402

PASS_POLICY_THRESHOLD = 0.5

# Tasks whose answer is a yes/no that is rare in nature, and the predicate that
# says which side an example is on.
BALANCED = {
    "should_pass": lambda t: t.gold == "YES",
    "ko": lambda t: bool(t.meta.get("has_ko")),
    "legality": lambda t: t.gold == "YES",
    "true_eye": lambda t: t.gold == "YES",
}


def should_pass_label(row: dict, board=None) -> Optional[bool]:
    """KataGo's verdict: pass when PASS is its top move by policy (or the pass
    policy alone exceeds 0.5). None when the row carries no labels.

    NOT "no evaluated move gains score against the root": the root value *is*
    the search's estimate of the best move, so `max(move) - root <= 0` is a
    coin flip on search noise. Measured on 556 self-play positions it called
    10 of the first 20 moves of games "should pass" and none of the positions
    that actually ended in two passes. Top-1-by-policy is also the definition
    `gen_play_sft_v6.py` uses for a terminal position, so the rules task and
    the play data agree on what "terminal" means.
    """
    evals = row.get("katago_evals")
    if not isinstance(evals, dict) or not evals:
        return None
    pass_policy = (evals.get("PASS") or {}).get("policy")
    if pass_policy is None:
        return None
    if pass_policy >= PASS_POLICY_THRESHOLD:
        return True
    allowed = set(legal_moves(board, row["to_move"])) | {"PASS"} if board else None
    best, best_p = None, -1.0
    for coord, m in evals.items():
        if not isinstance(m, dict):
            continue
        c = coord.upper()
        if allowed is not None and c not in allowed:
            continue
        p = m.get("policy", -1)
        if p is not None and p > best_p:
            best, best_p = c, p
    return best == "PASS"


def board_of(row: dict):
    return board_from_row(row)


def to_chat(task, position: dict) -> dict:
    return {
        "prompt": [{"role": "system", "content": SYSTEM_RULES},
                   {"role": "user", "content": task.question}],
        "completion": [{"role": "assistant", "content": f"ANSWER: {task.answer}"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "task": task.name,
        "position_id": position["id"],
        "split": position.get("split", "train"),
    }


def generate(positions: Iterable[dict], per_task: int, tasks: List[str],
             max_per_position: int = 3, seed: int = 17, verify: bool = True,
             log=print) -> Iterable[dict]:
    rng = random.Random(seed)
    quota = Counter({t: per_task for t in tasks})
    made = Counter()
    bad = Counter()
    yes_no = {t: Counter() for t in BALANCED}
    seen_positions = 0
    for row in positions:
        if all(made[t] >= quota[t] for t in tasks):
            break
        seen_positions += 1
        try:
            board = board_of(row)
        except Exception:
            continue
        color = row["to_move"]
        wanted = [t for t in tasks if made[t] < quota[t]]
        rng.shuffle(wanted)
        n_here = 0
        for t in wanted:
            if n_here >= max_per_position:
                break
            extra = {}
            if t == "should_pass":
                verdict = should_pass_label(row, board)
                if verdict is None:
                    continue
                extra["should_pass"] = verdict
            try:
                task = build_task(t, board, color, rng, **extra)
            except Exception:
                task = None
            if task is None:
                continue
            # Keep the binary tasks even. PASS is right in ~4% of positions and
            # a ko exists in ~1%; sampled naturally, "always answer NO" would
            # score 0.96 and 0.99 and the task would teach nothing. The quota
            # for these is whatever the rarer answer can supply.
            if t in BALANCED:
                positive = BALANCED[t](task)
                if not positive and yes_no[t][True] <= yes_no[t][False]:
                    continue
                yes_no[t][positive] += 1
            if verify and not grade_task(task, f"ANSWER:\n{task.answer}")["ok"]:
                bad[t] += 1        # the generator and the grader disagree — drop it
                continue
            made[t] += 1
            n_here += 1
            yield to_chat(task, row)
    log(f"[rules] scanned {seen_positions} positions; made {dict(made)}")
    for t in sorted(yes_no):
        if yes_no[t]:
            log(f"[rules] {t} balance yes/no: {yes_no[t][True]}/{yes_no[t][False]}")
    if bad:
        log(f"[rules] WARNING dropped self-inconsistent examples: {dict(bad)}")


def token_stats(rows: List[dict], model: str = "Qwen/Qwen3-8B",
                sample: int = 2000) -> Dict:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {}
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rng = random.Random(0)
    pick = rows if len(rows) <= sample else rng.sample(rows, sample)
    prompt_len, completion_len = [], []
    for r in pick:
        p = tok.apply_chat_template(r["prompt"], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False,
                                       enable_thinking=False)
        np_ = len(tok(p, add_special_tokens=False)["input_ids"])
        nf = len(tok(full, add_special_tokens=False)["input_ids"])
        prompt_len.append(np_)
        completion_len.append(nf - np_)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]

    return dict(n_sampled=len(pick),
                prompt_tokens=dict(mean=round(sum(prompt_len) / len(prompt_len), 1),
                                   p50=pct(prompt_len, 0.5), p95=pct(prompt_len, 0.95),
                                   max=max(prompt_len)),
                completion_tokens=dict(mean=round(sum(completion_len) / len(completion_len), 1),
                                       p50=pct(completion_len, 0.5),
                                       p95=pct(completion_len, 0.95),
                                       max=max(completion_len)),
                total_p95=pct([a + b for a, b in zip(prompt_len, completion_len)], 0.95))


def read_positions(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", default="data/labels_v6_merged.jsonl",
                    help="labelled positions — `should_pass` needs KataGo's verdict")
    ap.add_argument("--out", default="data/sft_rules_v6.jsonl")
    ap.add_argument("--per-task", type=int, default=28000)
    ap.add_argument("--tasks", default=",".join(SFT_TASKS))
    ap.add_argument("--max-per-position", type=int, default=3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip re-grading every generated answer (faster, riskier)")
    ap.add_argument("--no-token-stats", action="store_true")
    args = ap.parse_args(argv)

    tasks = [t for t in args.tasks.split(",") if t]
    t0 = time.time()
    train_path = args.out.replace(".jsonl", "_train.jsonl")
    eval_path = args.out.replace(".jsonl", "_eval.jsonl")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    counts = Counter()
    split_counts = Counter()
    kept: List[dict] = []
    with open(args.out, "w", encoding="utf-8") as fa, \
         open(train_path, "w", encoding="utf-8") as ftr, \
         open(eval_path, "w", encoding="utf-8") as fev:
        for row in generate(read_positions(args.positions), args.per_task, tasks,
                            args.max_per_position, args.seed, not args.no_verify):
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fa.write(line)
            (fev if row["split"] == "eval" else ftr).write(line)
            counts[row["task"]] += 1
            split_counts[row["split"]] += 1
            if len(kept) < 3000:
                kept.append(row)

    stats = dict(out=args.out, train=train_path, eval=eval_path,
                 total=sum(counts.values()), per_task=dict(counts),
                 per_split=dict(split_counts), seconds=round(time.time() - t0, 1))
    if not args.no_token_stats:
        stats["tokens"] = token_stats(kept)
    with open(args.out.replace(".jsonl", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
