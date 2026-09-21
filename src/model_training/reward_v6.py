"""
v6 reward — pure Python, no torch/trl imports, so `test_reward_v6.py` runs on
any host without the training environment.

The v5 stack rewarded a *ranking* the policy could not compute and a
*reasoning* string nothing could check (ADR 0007, docs/EXP06-EVIDENCE.md §1).
v6 replaces both. Four layers, total in [-0.1, +1.1]:

  format    0.10   all of GROUPS / THREATS / CANDIDATES / PLAN / MOVE present
  legality  0.30   the move is legal for the side to move (engine, not "is the
                   point empty" — that was the v4/v5 gate, and the model
                   happily proposed suicides)
  tier      0.60 x {1.0 top-1, 0.8 top-3, 0.6 top-10, 0.4 any other legal move}
                   LoGos tiers; ChessArena measured the continuous 1 - rank/n
                   reward to be worse.
  process  ±0.10   the GROUPS and THREATS the completion asserts, re-derived
                   from the board: right claims pay, hallucinated groups cost.

Optional ablation switch (`SCORE_LOSS=1`): -min(1, dscore/10) * 0.2, where
dscore is how much score the move gives up against KataGo's best.

Ranking is by KataGo policy over the evaluated points — the same definition as
`src/eval/topk_eval.py`, so the reward and the reported top-k never disagree.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from itertools import groupby
from typing import Dict, List, Optional, Tuple

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import Board, board_from_ascii, legal_moves  # noqa: E402
from play_v6 import parse_completion, verify_completion  # noqa: E402

# --- weights (referenced by the tests; tune here only) ---
W_FORMAT = 0.10
W_LEGALITY = 0.30
W_TIER = 0.60
W_PROCESS = 0.10
TIERS = ((1, 1.0), (3, 0.8), (10, 0.6))
TIER_OTHER_LEGAL = 0.4
SCORE_LOSS_WEIGHT = 0.2
SCORE_LOSS_CAP = 10.0

PLAYER_RE = re.compile(r"Player to move:\s*(Black|White)", re.IGNORECASE)


# ================= prompt -> position =================
@lru_cache(maxsize=4096)
def position_of(prompt: str) -> Optional[Tuple[Board, str]]:
    """Board + side to move, parsed out of the (chat-templated) prompt.

    Cached: TRL hands the same prompt once per generation — 16 times per group
    — and re-deriving groups and liberties for each of them is pure waste.
    """
    try:
        board = board_from_ascii(prompt)
    except ValueError:
        return None
    m = PLAYER_RE.search(prompt)
    if not m:
        return None
    return board, ("B" if m.group(1).lower() == "black" else "W")


@lru_cache(maxsize=4096)
def legal_set(prompt: str) -> frozenset:
    pos = position_of(prompt)
    if pos is None:
        return frozenset()
    board, color = pos
    return frozenset(legal_moves(board, color))


# ================= layers =================
def format_reward(completion: str) -> float:
    parsed = parse_completion(completion)
    ok = (parsed["move"] is not None and parsed["has_reasoning"]
          and all(parsed[k] is not None
                  for k in ("groups", "threats", "candidates", "plan")))
    return W_FORMAT if ok else 0.0


def legality_reward(prompt: str, move: Optional[str]) -> float:
    if not move:
        return 0.0
    if move == "PASS":
        return W_LEGALITY
    return W_LEGALITY if move in legal_set(prompt) else 0.0


def policy_rank(move: str, evals: dict) -> Optional[int]:
    """1-based rank by KataGo policy over the evaluated points (policy >= 0);
    identical to src/eval/topk_eval.katago_rank."""
    if not move or not isinstance(evals, dict):
        return None
    ranked = sorted(((c.upper(), m.get("policy", -1)) for c, m in evals.items()
                     if isinstance(m, dict) and m.get("policy", -1) is not None
                     and m.get("policy", -1) >= 0),
                    key=lambda kv: -kv[1])
    for i, (c, _) in enumerate(ranked):
        if c == move.upper():
            return i + 1
    return None


def tier_reward(prompt: str, move: Optional[str], evals: dict) -> float:
    if not move or legality_reward(prompt, move) == 0.0:
        return 0.0
    rank = policy_rank(move, evals)
    if rank is None:
        return W_TIER * TIER_OTHER_LEGAL
    for limit, value in TIERS:
        if rank <= limit:
            return W_TIER * value
    # Past the ladder the reward used to collapse onto one constant, so a move
    # at rank 11 and a move at rank 45 were worth exactly the same. The median
    # position in this corpus has 45 legal moves and only 12 of them carry a
    # KataGo search result, so that dead zone covered ~3/4 of the move space:
    # nothing separated "slightly loose" from "fills its own eye". exp06c run 1
    # (W&B b9993420) spent 2,500 steps in it — train tier rose 0.439 -> 0.490
    # while held-out top-1 stayed at 0.36 and frac_reward_zero_std climbed
    # 0.03 -> 0.33 as the groups went degenerate. Ramp the tail down by policy
    # rank instead: continuous at the ladder's edge (rank 11 of 45 legal scores
    # 0.97 x TIER_OTHER_LEGAL), zero for the worst legal move on the board.
    # This is v4's rank-percentile reward, restricted to the tail.
    n_legal = sum(1 for m in evals.values()
                  if isinstance(m, dict) and m.get("policy", -1) is not None
                  and m.get("policy", -1) >= 0)
    last = TIERS[-1][0]
    if n_legal <= last + 1:
        return W_TIER * TIER_OTHER_LEGAL
    frac = (n_legal - rank) / (n_legal - last)
    return W_TIER * TIER_OTHER_LEGAL * max(0.0, min(1.0, frac))


def process_reward(prompt: str, completion: str) -> float:
    """[-W_PROCESS, +W_PROCESS] for the GROUPS / THREATS claims.

    Half the weight for group precision (every named group must exist with the
    stated liberty count), half for naming exactly the groups that are in
    atari. Both are scored from -1 to +1, so a completion that invents groups
    is worse off than one that says nothing — and a completion that omits a
    field scores 0 for it, not a penalty: leaving the block out is already
    punished by the format term, and only a *claim* can be false.
    """
    pos = position_of(prompt)
    if pos is None:
        return 0.0
    board, color = pos
    v = verify_completion(board, color, completion)
    g, t = v["groups"], v["threats"]
    group_score = (2.0 * g["precision"] - 1.0) if g["n"] else 0.0
    if v["parsed"]["threats"] is None:
        threat_score = 0.0
    elif t["ok"]:
        threat_score = 1.0
    elif t["recall"] > 0:
        threat_score = 2.0 * t["recall"] - 1.0 - min(1.0, 0.5 * t["extra"])
    else:
        threat_score = -1.0
    threat_score = max(-1.0, min(1.0, threat_score))
    return W_PROCESS * 0.5 * (group_score + threat_score)


def score_loss_penalty(move: Optional[str], evals: dict,
                       weight: float = SCORE_LOSS_WEIGHT) -> float:
    """Ablation switch: how much score the move gives up against the best
    evaluated move, capped at SCORE_LOSS_CAP points."""
    if not move or not isinstance(evals, dict):
        return 0.0
    scores = [m["scoreLead"] for m in evals.values()
              if isinstance(m, dict) and m.get("scoreLead") is not None]
    if not scores:
        return 0.0
    entry = evals.get(move.upper())
    if not isinstance(entry, dict) or entry.get("scoreLead") is None:
        return -weight            # unevaluated move: treat as the full loss
    delta = max(0.0, max(scores) - float(entry["scoreLead"]))
    return -weight * min(1.0, delta / SCORE_LOSS_CAP)


# ================= composition =================
def total_reward(prompt: str, completion: str, evals: dict,
                 score_loss: bool = False) -> Dict[str, float]:
    move = parse_completion(completion)["move"]
    parts = dict(
        format=format_reward(completion),
        legality=legality_reward(prompt, move),
        tier=tier_reward(prompt, move, evals),
        process=process_reward(prompt, completion),
    )
    if score_loss:
        parts["score_loss"] = score_loss_penalty(move, evals)
    parts["total"] = round(sum(parts.values()), 6)
    return parts


def group_reward_std(rewards: List[float]) -> float:
    """Population std of one prompt's generations — the number that decides
    whether the group produces any gradient at all (CLAUDE.md: TRL's own
    `frac_reward_zero_std` is only comparable under scale_rewards='group')."""
    n = len(rewards)
    if n < 2:
        return 0.0
    mean = sum(rewards) / n
    return (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5


def group_spans(prompts: List[str]) -> List[List[int]]:
    """TRL passes each prompt's generations contiguously."""
    return [list(g) for _, g in groupby(range(len(prompts)), key=lambda i: prompts[i])]
