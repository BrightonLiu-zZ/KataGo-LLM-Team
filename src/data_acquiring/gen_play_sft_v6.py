"""Generate the play-SFT dataset for exp06b (ADR 0007 Stage 2) — a LoGos-style
templated cold start.

Every completion is the fixed v6 template, and every field in it is produced by
the rules engine or by KataGo; no LLM wrote any of this text:

    REASONING:
    GROUPS: B{D4,E4}=3 W{C3}=1 ...            <- board_utils
    THREATS: W{C3} in atari -> capture at B3  <- board_utils
    CANDIDATES: B3 captures W{C3} (+2.1); ... <- KataGo top-3 by policy,
                                                 annotated by the engine,
                                                 score change vs the root
    PLAN: ...                                 <- template, from the move's class
    MOVE: B3                                  <- KataGo top-1 (PASS if pass wins)

The prompt is the v4/v5 user prompt with one change: "Valid empty coordinates"
lists the *legal* moves, because the v5 gate only checked emptiness and the
model duly proposed suicides.

    python src/data_acquiring/gen_play_sft_v6.py \
        --positions data/labels_v6/merged.jsonl --rows 120000

Writes `data/sft_play_v6.jsonl` + `_train`/`_eval`, two position files in the
v5 eval schema (with `pass_is_top`, so the terminal-PASS gate can be measured)
— `data/eval_positions_v6.jsonl` for `src/eval/topk_eval.py` and
`data/grpo_positions_v6_train.jsonl` as exp06c's GRPO prompt mix — and a stats
file with the audit result.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import Board, board_from_ascii, board_from_row, legal_moves  # noqa: E402
from play_v6 import (  # noqa: E402
    SYSTEM_PROMPT_V6, build_completion, build_user_prompt, verify_completion,
)

VALID_LINE_RE = re.compile(r"Valid empty coordinates: \[(.*?)\]", re.DOTALL)
TERMINAL_FRACTION = 0.05


def board_of(row: dict) -> Board:
    return board_from_row(row)


def target_move(board: Board, color: str, evals: dict) -> Optional[str]:
    """KataGo's top move by policy, restricted to moves that are actually
    legal for this player (a positive policy on a ko point would otherwise
    teach an illegal move)."""
    allowed = set(legal_moves(board, color)) | {"PASS"}
    best, best_p = None, -1.0
    for coord, m in evals.items():
        if not isinstance(m, dict):
            continue
        c = coord.upper()
        if c not in allowed:
            continue
        p = m.get("policy", -1)
        if p is not None and p > best_p:
            best, best_p = c, p
    return best


def user_prompt_for(row: dict, board: Board, color: str) -> str:
    """v5's prompt with the legal list. Human rows keep their original text
    (they carry a real "Last moves:" line that the board cannot reproduce);
    replayed rows are rendered from the move list."""
    original = row.get("user_prompt")
    if original:
        legal = legal_moves(board, color)
        return VALID_LINE_RE.sub(
            lambda m: f"Valid empty coordinates: [{', '.join(legal)}]", original)
    return build_user_prompt(board, color)


def to_chat(row: dict, prompt: str, completion: str, move: str,
            terminal: bool) -> dict:
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT_V6},
                   {"role": "user", "content": prompt}],
        "completion": [{"role": "assistant", "content": completion}],
        "chat_template_kwargs": {"enable_thinking": False},
        "position_id": row["id"],
        "source": row.get("source"),
        "split": row.get("split", "train"),
        "move": move,
        "terminal": terminal,
    }


def build_row(row: dict) -> Optional[Tuple[dict, dict]]:
    """(sft row, eval row) or None when the position cannot be templated."""
    evals = row.get("katago_evals")
    if not isinstance(evals, dict) or not evals:
        return None
    try:
        board = board_of(row)
    except Exception:
        return None
    color = row["to_move"]
    move = target_move(board, color, evals)
    if move is None:
        return None
    prompt = user_prompt_for(row, board, color)
    completion = build_completion(board, color, evals, row.get("root_scoreLead"), move)
    terminal = move == "PASS"
    sft = to_chat(row, prompt, completion, move, terminal)
    ev = dict(original_id=row["id"], user_prompt=prompt,
              katago_evals=slim_evals(evals),
              root_winrate=row.get("root_winrate"),
              root_scoreLead=row.get("root_scoreLead"),
              pass_is_top=terminal, source=row.get("source"))
    return sft, ev


SLIM_KEYS = ("policy", "winrate", "scoreLead")


def slim_evals(evals: dict) -> dict:
    """Keep exactly the v5 three fields per point.

    `katago_label.py` also stores `visits` and, for the top three moves, `pv`.
    Those are what the CANDIDATES field is built from at data-build time, but
    they make the per-point dicts *ragged*, and `datasets` has to infer one
    Arrow struct for all 82 of them across 100k rows. Same schema as v5 keeps
    the GRPO dataset loading exactly as it did before.
    """
    return {c: {k: m.get(k) for k in SLIM_KEYS}
            for c, m in evals.items() if isinstance(m, dict)}


def read_rows(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit(rows: List[dict], n: int, seed: int = 0) -> Dict:
    """Re-derive every claim from the engine. A contradiction here means the
    generator and the verifier (which the v6 reward uses) disagree."""
    rng = random.Random(seed)
    pick = rows if len(rows) <= n else rng.sample(rows, n)
    bad = Counter()
    for r in pick:
        board = board_from_ascii(r["prompt"][1]["content"])
        color = "B" if "Player to move: Black" in r["prompt"][1]["content"] else "W"
        v = verify_completion(board, color, r["completion"][0]["content"])
        if not v["format_ok"]:
            bad["format"] += 1
        if v["groups"]["precision"] < 1.0:
            bad["groups"] += 1
        if not v["threats"]["ok"]:
            bad["threats"] += 1
        move = v["parsed"]["move"]
        if move != r["move"]:
            bad["move_mismatch"] += 1
        elif move != "PASS" and move not in set(legal_moves(board, color)):
            bad["illegal_move"] += 1
    return dict(audited=len(pick), contradictions=dict(bad),
                clean=len(pick) - sum(bad.values()))


def token_stats(rows: List[dict], model: str = "Qwen/Qwen3-8B", sample: int = 2000) -> Dict:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {}
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rng = random.Random(0)
    pick = rows if len(rows) <= sample else rng.sample(rows, sample)
    prompt_len, comp_len = [], []
    for r in pick:
        p = tok.apply_chat_template(r["prompt"], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False,
                                       enable_thinking=False)
        np_ = len(tok(p, add_special_tokens=False)["input_ids"])
        prompt_len.append(np_)
        comp_len.append(len(tok(full, add_special_tokens=False)["input_ids"]) - np_)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]

    return dict(n_sampled=len(pick),
                prompt_tokens=dict(mean=round(sum(prompt_len) / len(prompt_len), 1),
                                   p50=pct(prompt_len, 0.5), p95=pct(prompt_len, 0.95)),
                completion_tokens=dict(mean=round(sum(comp_len) / len(comp_len), 1),
                                       p50=pct(comp_len, 0.5), p95=pct(comp_len, 0.95),
                                       max=max(comp_len)),
                total_p95=pct([a + b for a, b in zip(prompt_len, comp_len)], 0.95))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", default="data/labels_v6/merged.jsonl",
                    help="labelled positions (katago_label.py output)")
    ap.add_argument("--extra-positions", default=None,
                    help="second labelled file, e.g. the human rows")
    ap.add_argument("--out", default="data/sft_play_v6.jsonl")
    ap.add_argument("--eval-positions-out", default="data/eval_positions_v6.jsonl")
    ap.add_argument("--grpo-positions-out", default="data/grpo_positions_v6_train.jsonl",
                    help="train-split positions in the v5 eval schema — the prompt "
                         "mix exp06c's GRPO trains on")
    ap.add_argument("--rows", type=int, default=120000)
    ap.add_argument("--terminal-fraction", type=float, default=TERMINAL_FRACTION)
    ap.add_argument("--audit-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--no-token-stats", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    train_path = args.out.replace(".jsonl", "_train.jsonl")
    eval_path = args.out.replace(".jsonl", "_eval.jsonl")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    terminal_quota = int(args.rows * args.terminal_fraction)
    normal_quota = args.rows - terminal_quota
    counts = Counter()
    kept_sample: List[dict] = []
    n_terminal = n_normal = 0
    skipped = 0

    def sources():
        yield from read_rows(args.positions)
        if args.extra_positions and os.path.exists(args.extra_positions):
            yield from read_rows(args.extra_positions)

    with open(args.out, "w", encoding="utf-8") as fa, \
         open(train_path, "w", encoding="utf-8") as ftr, \
         open(eval_path, "w", encoding="utf-8") as fev, \
         open(args.eval_positions_out, "w", encoding="utf-8") as fep, \
         open(args.grpo_positions_out, "w", encoding="utf-8") as fgp:
        for row in sources():
            if n_terminal >= terminal_quota and n_normal >= normal_quota:
                break
            built = build_row(row)
            if built is None:
                skipped += 1
                continue
            sft, ev = built
            if sft["terminal"]:
                if n_terminal >= terminal_quota:
                    continue
                n_terminal += 1
            else:
                if n_normal >= normal_quota:
                    continue
                n_normal += 1
            line = json.dumps(sft, ensure_ascii=False) + "\n"
            fa.write(line)
            counts[sft["source"] or "?"] += 1
            if sft["split"] == "eval":
                fev.write(line)
                fep.write(json.dumps(ev, ensure_ascii=False) + "\n")
            else:
                ftr.write(line)
                fgp.write(json.dumps(ev, ensure_ascii=False) + "\n")
            if len(kept_sample) < 4000:
                kept_sample.append(sft)

    stats = dict(out=args.out, train=train_path, eval=eval_path,
                 eval_positions=args.eval_positions_out,
                 grpo_positions=args.grpo_positions_out,
                 rows=n_terminal + n_normal, terminal=n_terminal,
                 terminal_fraction=round(n_terminal / max(1, n_terminal + n_normal), 4),
                 per_source=dict(counts), skipped_unlabelled=skipped,
                 seconds=round(time.time() - t0, 1))
    stats["audit"] = audit(kept_sample, args.audit_n, args.seed)
    if not args.no_token_stats:
        stats["tokens"] = token_stats(kept_sample)
    with open(args.out.replace(".jsonl", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
