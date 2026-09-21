"""The v6 play format: prompt, templated completion, parser and verifier.

ADR 0007 Stage 2 fixes the answer shape so that every field is checkable by the
rules engine or by KataGo — no LLM-written prose anywhere in the training data:

    REASONING:
    GROUPS: B{D4,E4}=3 B{G7}=4 W{C3}=1 W{F5,F6}=2
    THREATS: W{C3} in atari -> capture at B3 | own groups safe
    CANDIDATES: B3 captures W{C3} (+2.1); E5 extends (+0.6); G3 (-0.4)
    PLAN: capture C3 and keep the lower-left group connected.
    MOVE: B3

GROUPS and THREATS come from `board_utils` (the engine the GTP bot plays with);
CANDIDATES are KataGo's top three by policy, annotated by the engine, with the
score change against the root; MOVE is KataGo's top-1.

Three consumers: `gen_play_sft_v6.py` writes it, `reward_v6.py` verifies it
(the process term), `topk_eval.py` / `llm_gtp.py` prompt with it.

The user prompt is byte-identical to v4/v5's except that "Valid empty
coordinates" lists the *legal* moves — suicides and the ko point are dropped,
because the v5 gate only checked emptiness and the model duly proposed
suicides (30% of moves ended in a forced pass against GnuGo).
"""
from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board_utils import (  # noqa: E402
    Board, all_groups, capture_moves, escape_moves, group_containing, groups_in_atari,
    letter_of, next_state, opponent, point, render_groups, render_threats,
    sort_coords, stone_of,
)
from llm_gtp import BLACK  # noqa: E402

SYSTEM_PROMPT_V6 = (
    "You are a 9x9 Go (Weiqi) player. "
    "Board notation: '.' = empty, 'X' = Black, 'O' = White. "
    "Columns: A-J (no I). Rows: 1 (bottom) to 9 (top). "
    "You MUST only play on a coordinate listed in the valid coordinates.\n\n"
    "Respond in exactly this format:\n"
    "REASONING:\n"
    "GROUPS: every group on the board as COLOR{stones}=liberties, in row order from row 1\n"
    "THREATS: every group in atari and what can be done about it, "
    "or 'own groups safe'\n"
    "CANDIDATES: up to three moves, each with what it does and the score it gains\n"
    "PLAN: one sentence\n"
    "MOVE: [coordinate, e.g. D4, or PASS]"
)

MAX_GROUPS = 10          # keeps the completion inside the 150-300 token budget
MAX_CANDIDATES = 3

FIELD_RE = {
    "groups": re.compile(r"^GROUPS:\s*(.*)$", re.MULTILINE),
    "threats": re.compile(r"^THREATS:\s*(.*)$", re.MULTILINE),
    "candidates": re.compile(r"^CANDIDATES:\s*(.*)$", re.MULTILINE),
    "plan": re.compile(r"^PLAN:\s*(.*)$", re.MULTILINE),
}
MOVE_RE = re.compile(r"^MOVE:\s*\**\s*([A-HJ][1-9]|PASS)\s*\**\s*$",
                     re.MULTILINE | re.IGNORECASE)
GROUP_TOKEN_RE = re.compile(r"([BW])\{([^}]*)\}=(\d+)")


# --------------------------------------------------------------------------
# prompt
# --------------------------------------------------------------------------
def build_user_prompt(board: Board, color: str) -> str:
    return board.build_user_prompt(letter_of(color), valid_list="legal")


# --------------------------------------------------------------------------
# move annotation (engine-derived, deterministic)
# --------------------------------------------------------------------------
def annotate_move(board: Board, color: str, move: str) -> Tuple[str, str]:
    """(category, phrase) — what this move does, in the engine's words."""
    if move.upper() == "PASS":
        return "pass", "passes"
    stone = stone_of(color)
    if not board.is_legal(letter_of(color), move):
        return "illegal", "is not legal"

    caps = capture_moves(board, color)
    if move in caps:
        victims = _groups_of(board, caps[move])
        return "capture", f"captures {victims}"

    own_atari = groups_in_atari(board, stone)
    if own_atari:
        esc = escape_moves(board, color)
        if move in esc:
            return "save", f"saves {_groups_of(board, esc[move])}"

    nb, _ = next_state(board, color, move)
    new_atari = {g.stones for g in groups_in_atari(nb, opponent(stone))}
    old_atari = {g.stones for g in groups_in_atari(board, opponent(stone))}
    fresh = new_atari - old_atari
    if fresh:
        stones = sorted(fresh)[0]
        letter = "W" if stone == BLACK else "B"
        return "atari", f"ataris {letter}{{{','.join(stones)}}}"

    r, c = point(move)
    own_neighbours = {tuple(g.stones) for g in
                      (group_containing(board, _coord(nr, nc))
                       for nr, nc in board._neighbors(r, c)
                       if board.grid[nr][nc] == stone) if g}
    if len(own_neighbours) >= 2:
        return "connect", "connects two groups"
    if len(own_neighbours) == 1:
        return "extend", "extends"
    if any(board.grid[nr][nc] == opponent(stone) for nr, nc in board._neighbors(r, c)):
        return "approach", "approaches"
    line = min(r, c, 8 - r, 8 - c) + 1
    return "open", f"takes the open point on line {line}"


def _coord(r: int, c: int) -> str:
    return Board.coord_str(r, c)


def _groups_of(board: Board, stones: List[str]) -> str:
    """Render the groups the given stones belong to, e.g. `W{C3}`."""
    seen, parts = set(), []
    for s in sort_coords(stones):
        if s in seen:
            continue
        g = group_containing(board, s)
        if g is None:
            parts.append(f"?{{{s}}}")
            seen.add(s)
            continue
        seen.update(g.stones)
        parts.append(f"{g.color}{{{','.join(g.stones)}}}")
    return " ".join(parts)


# --------------------------------------------------------------------------
# completion
# --------------------------------------------------------------------------
def score_delta(evals: dict, move: str, root_score: Optional[float]) -> Optional[float]:
    """Score this move gains for the side to move, against the root."""
    entry = evals.get("PASS" if move.upper() == "PASS" else move.upper())
    if not isinstance(entry, dict) or entry.get("scoreLead") is None or root_score is None:
        return None
    return float(entry["scoreLead"]) - float(root_score)


def top_moves(evals: dict, k: int = MAX_CANDIDATES, searched_only: bool = True) -> List[str]:
    """KataGo's k best points by policy. `searched_only` keeps the ones the
    search actually visited (they carry scoreLead), which is what CANDIDATES
    needs; the top-1 target uses the full policy order."""
    items = [(c.upper(), m) for c, m in evals.items()
             if isinstance(m, dict) and m.get("policy", -1) >= 0
             and (not searched_only or m.get("scoreLead") is not None)]
    items.sort(key=lambda kv: -kv[1]["policy"])
    return [c for c, _ in items[:k]]


def build_candidates(board: Board, color: str, evals: dict, root_score: Optional[float],
                     k: int = MAX_CANDIDATES) -> str:
    parts = []
    for mv in top_moves(evals, k):
        _, phrase = annotate_move(board, color, mv)
        delta = score_delta(evals, mv, root_score)
        d = f" ({delta:+.1f})" if delta is not None else ""
        parts.append(f"{mv} {phrase}{d}" if phrase else f"{mv}{d}")
    return "; ".join(parts) if parts else "none"


def build_plan(board: Board, color: str, move: str) -> str:
    cat, _ = annotate_move(board, color, move)
    if cat == "pass":
        return "nothing left to gain here, so pass."
    caps = capture_moves(board, color)
    if cat == "capture":
        return f"capture {_groups_of(board, caps[move])} at {move} and take the points."
    if cat == "save":
        esc = escape_moves(board, color)
        return f"play {move} to save {_groups_of(board, esc[move])}."
    if cat == "atari":
        _, phrase = annotate_move(board, color, move)
        return f"play {move}, which {phrase}, and keep the pressure on."
    if cat == "connect":
        return f"play {move} to connect the groups into one strong shape."
    if cat == "extend":
        return f"extend at {move} to give the group more liberties."
    if cat == "approach":
        return f"play {move} to press against the opponent stones."
    return f"take the open point at {move}."


def build_completion(board: Board, color: str, evals: dict, root_score: Optional[float],
                     move: str, max_groups: int = MAX_GROUPS) -> str:
    return (
        "REASONING:\n"
        f"GROUPS: {render_groups(board, max_groups)}\n"
        f"THREATS: {render_threats(board, color)}\n"
        f"CANDIDATES: {build_candidates(board, color, evals, root_score)}\n"
        f"PLAN: {build_plan(board, color, move)}\n"
        f"MOVE: {move.upper()}"
    )


# --------------------------------------------------------------------------
# parsing and verification (the reward's process term)
# --------------------------------------------------------------------------
def parse_completion(text: str) -> Dict[str, Optional[str]]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    out: Dict[str, Optional[str]] = {}
    for name, rx in FIELD_RE.items():
        m = rx.search(text)
        out[name] = m.group(1).strip() if m else None
    m = MOVE_RE.search(text)
    if not m:  # tolerate a MOVE: with trailing prose, as the gate does
        m = re.search(r"MOVE:\s*\**\s*([A-HJ][1-9]|PASS)", text, re.IGNORECASE)
    out["move"] = m.group(1).upper() if m else None
    out["has_reasoning"] = "REASONING:" in text.upper()
    return out


def claimed_groups(groups_field: str) -> List[Tuple[str, frozenset, int]]:
    if not groups_field:
        return []
    return [(c, frozenset(s.replace(" ", "").split(",")) - {""}, int(libs))
            for c, s, libs in GROUP_TOKEN_RE.findall(groups_field.upper())]


def verify_groups(board: Board, groups_field: Optional[str]) -> Dict:
    """How many of the claimed groups exist exactly as claimed.

    Precision, not recall: the completion is allowed to summarise (`+N more`),
    but every group it does name must be a real group with the stated liberty
    count. A hallucinated group is what the process penalty is for.
    """
    groups = all_groups(board)
    truth = {(g.color, frozenset(g.stones)): g.n_liberties for g in groups}
    atari_truth = {(g.color, frozenset(g.stones)) for g in groups if g.in_atari}
    claims = claimed_groups(groups_field or "")
    if not claims:
        # An empty board really has no groups: "none" is the correct answer,
        # not a failure to name anything.
        empty_ok = not groups and bool(groups_field) and "NONE" in groups_field.upper()
        return dict(n=0, correct=0, precision=1.0 if empty_ok else 0.0,
                    covers_atari=not atari_truth)
    correct = sum(1 for c, stones, libs in claims if truth.get((c, stones)) == libs)
    claimed_keys = {(c, stones) for c, stones, _ in claims}
    return dict(n=len(claims), correct=correct,
                precision=round(correct / len(claims), 4),
                covers_atari=atari_truth <= claimed_keys)


def verify_threats(board: Board, color: str, threats_field: Optional[str]) -> Dict:
    """Did the completion name the groups that really are in atari, and no
    others? Graded on the coordinates it mentions, not on the wording."""
    if threats_field is None:
        return dict(ok=False, said_safe=False, recall=0.0, extra=0)
    said = set(re.findall(r"\b[A-HJ][1-9]\b", threats_field.upper()))
    atari = groups_in_atari(board)
    gold_stones = [set(g.stones) for g in atari]
    gold_all = set().union(*gold_stones) if gold_stones else set()
    liberties = set().union(*[set(g.liberties) for g in atari]) if atari else set()
    if not atari:
        ok = ("SAFE" in threats_field.upper() or "NONE" in threats_field.upper()) \
            and not said
        return dict(ok=ok, said_safe=True, recall=1.0 if ok else 0.0, extra=len(said))
    hit = sum(1 for g in gold_stones if said & g)
    extra = len(said - gold_all - liberties)
    return dict(ok=(hit == len(gold_stones) and extra == 0),
                said_safe=False, recall=round(hit / len(gold_stones), 4), extra=extra)


def verify_completion(board: Board, color: str, text: str) -> Dict:
    """Everything reward_v6's process term needs, in one call."""
    parsed = parse_completion(text)
    g = verify_groups(board, parsed["groups"])
    t = verify_threats(board, color, parsed["threats"])
    fields_present = all(parsed[k] is not None
                         for k in ("groups", "threats", "candidates", "plan"))
    return dict(parsed=parsed, groups=g, threats=t,
                format_ok=bool(fields_present and parsed["move"] and parsed["has_reasoning"]))
