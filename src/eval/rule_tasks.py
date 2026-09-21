"""The rule questions: how they are asked, what the right answer is, and how an
answer is graded. One definition, two consumers — `src/eval/rule_probe.py`
(measurement) and `src/data_acquiring/gen_rules_tasks_v6.py` (training data) —
so exp06a is probed on exactly the format it was trained on.

Ground truth comes from `board_utils`, i.e. from the same rules engine the GTP
bot plays with; nothing here knows about KataGo (the one task that needs it,
`should_pass`, takes the verdict as an argument).

Wording note: the four tasks that already exist in `docs/EXP06-EVIDENCE.md` §3
(liberties, atari_list, capture, legality) keep their prototype wording
byte-for-byte, so the base / v4 / v5c numbers measured on 2026-08-22 stay
comparable with everything measured from here on.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import (  # noqa: E402
    Board, all_groups, capture_moves, empty_points, escape_moves, groups_in_atari,
    ko_coord, legal_moves, next_state, stone_of, true_eyes,
)
from llm_gtp import BLACK, EMPTY  # noqa: E402

SYSTEM_RULES = (
    "You are an expert 9x9 Go (Weiqi) referee. Board notation: '.' = empty, 'X' = Black, "
    "'O' = White. Columns: A-J (no I), rows 1 (bottom) to 9 (top). A group is a set of "
    "same-colour stones connected orthogonally; its liberties are the empty points "
    "orthogonally adjacent to any stone of the group. A group with exactly one liberty is in "
    "atari. Answer precisely. End your reply with a line 'ANSWER: <answer>'."
)

COORD_RE = re.compile(r"\b([A-HJ][1-9])\b")
ROW_RE = re.compile(r"^\s*([1-9])\s+([.XO](?:\s+[.XO]){8})\s*$", re.MULTILINE)
GROUP_RE = re.compile(r"\b([BW])\s*\{([^}]*)\}\s*=\s*(\d+)")


def full_name(color: str) -> str:
    return "Black" if stone_of(color) == BLACK else "White"


# --------------------------------------------------------------------------
# answer extraction
# --------------------------------------------------------------------------
def answer_body(text: str) -> str:
    """Everything after the last 'ANSWER:' marker (the whole tail, so
    multi-line answers such as a board survive); the last line otherwise."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    idx = text.upper().rfind("ANSWER:")
    if idx >= 0:
        return text[idx + len("ANSWER:"):].strip()
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    return lines[-1].strip() if lines else ""


def _yes_no(ans: str) -> str:
    a = ans.upper()
    has_yes, has_no = "YES" in a, "NO" in a
    if has_yes and not has_no:
        return "YES"
    if has_no and not has_yes:
        return "NO"
    if has_yes and has_no:      # "not NO, YES" — first token wins
        return "YES" if a.index("YES") < a.index("NO") else "NO"
    return "?"


def _coords(ans: str) -> List[str]:
    return COORD_RE.findall(ans.upper())


def _f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(pred), tp / len(gold)
    return 2 * prec * rec / (prec + rec)


# --------------------------------------------------------------------------
# task registry
# --------------------------------------------------------------------------
@dataclass
class Task:
    """One asked-and-answered question."""
    name: str
    question: str
    answer: str                     # the reference completion (after ANSWER:)
    meta: Dict = field(default_factory=dict)
    gold: object = None             # machine-readable ground truth for grading


@dataclass
class TaskSpec:
    name: str
    build: Callable                 # (board, color, rng, **extra) -> Task | None
    grade: Callable                 # (task, model_answer_body) -> dict(ok=..., ...)


SPECS: Dict[str, TaskSpec] = {}


def register(name):
    def deco(build_grade):
        build, grade = build_grade()
        SPECS[name] = TaskSpec(name, build, grade)
        return build_grade
    return deco


# ---- liberties: how many liberties does one group have -------------------
@register("liberties")
def _liberties():
    def build(board, color, rng, **_):
        gs = all_groups(board)
        if not gs:
            return None
        g = rng.choice(gs)
        stone = rng.choice(list(g.stones))
        return Task(
            "liberties",
            f"{board.render_ascii()}\n\nHow many liberties does the group containing "
            f"the stone at {stone} have?",
            str(g.n_liberties),
            meta=dict(size=len(g.stones), stone=stone),
            gold=g.n_liberties,
        )

    def grade(task, ans):
        nums = re.findall(r"\d+", ans)
        return dict(ok=bool(nums) and int(nums[0]) == task.gold, pred=ans[:40])

    return build, grade


# ---- groups: every group with its liberty count --------------------------
@register("groups")
def _groups():
    def build(board, color, rng, **_):
        gs = all_groups(board)
        if not gs:
            return None
        return Task(
            "groups",
            f"{board.render_ascii()}\n\nList every group on the board in the format "
            f"COLOR{{stones}}=liberties, for example B{{D4,E4}}=3, separated by spaces, "
            f"in row order from row 1.",
            " ".join(g.render() for g in gs),
            meta=dict(n=len(gs)),
            gold=[(g.color, frozenset(g.stones), g.n_liberties) for g in gs],
        )

    def grade(task, ans):
        pred = set()
        for c, stones, libs in GROUP_RE.findall(ans.upper().replace(" ,", ",")):
            pred.add((c, frozenset(_coords(stones)), int(libs)))
        gold = set(task.gold)
        return dict(ok=pred == gold, f1=_f1(pred, gold), n_pred=len(pred))

    return build, grade


# ---- atari list ----------------------------------------------------------
@register("atari_list")
def _atari_list():
    def build(board, color, rng, **_):
        if not all_groups(board):
            return None
        atari = groups_in_atari(board)
        ans = ", ".join(g.stones[0] for g in atari) if atari else "NONE"
        return Task(
            "atari_list",
            f"{board.render_ascii()}\n\nList every group (Black or White) that is in "
            f"atari, giving one stone coordinate per group, comma-separated. If none, "
            f"answer NONE.",
            ans,
            meta=dict(n=len(atari)),
            gold=[frozenset(g.stones) for g in atari],
        )

    def grade(task, ans):
        pred = set(_coords(ans))
        gold_groups = [set(g) for g in task.gold]
        if not gold_groups:
            return dict(ok=("NONE" in ans.upper()) and not pred, recall=1.0, extra=0)
        hit = sum(1 for g in gold_groups if pred & g)
        extra = len(pred - set().union(*gold_groups))
        return dict(ok=(hit == len(gold_groups) and extra == 0),
                    recall=hit / len(gold_groups), extra=extra)

    return build, grade


# ---- capture -------------------------------------------------------------
@register("capture")
def _capture():
    def build(board, color, rng, **_):
        caps = capture_moves(board, color)
        if not caps:
            return None
        return Task(
            "capture",
            f"{board.render_ascii()}\n\n{full_name(color)} to move. Which move captures "
            f"opponent stones right now? Answer with one coordinate.",
            sorted(caps)[0],
            meta=dict(n=len(caps)),
            gold=sorted(caps),
        )

    def grade(task, ans):
        got = _coords(ans)
        return dict(ok=bool(got) and got[0] in task.gold, pred=got[:1])

    return build, grade


# ---- escape --------------------------------------------------------------
@register("escape")
def _escape():
    def build(board, color, rng, **_):
        own_atari = groups_in_atari(board, color)
        if not own_atari:
            return None
        g = rng.choice(own_atari)
        esc = escape_moves(board, color, g)
        ans = sorted(esc)[0] if esc else "NONE"
        return Task(
            "escape",
            f"{board.render_ascii()}\n\n{full_name(color)} to move. The {full_name(color)} "
            f"group containing {g.stones[0]} is in atari. Which move saves it? Answer with "
            f"one coordinate, or NONE if it cannot be saved.",
            ans,
            meta=dict(saveable=bool(esc)),
            gold=sorted(esc),
        )

    def grade(task, ans):
        got = _coords(ans)
        if not task.gold:
            return dict(ok="NONE" in ans.upper() and not got)
        return dict(ok=bool(got) and got[0] in task.gold, pred=got[:1])

    return build, grade


# ---- legality (one point, YES/NO) ---------------------------------------
@register("legality")
def _legality():
    def build(board, color, rng, **_):
        empties = empty_points(board)
        legal = set(legal_moves(board, color))
        illegal_empty = [p for p in empties if p not in legal]
        occupied = [Board.coord_str(r, c) for r in range(9) for c in range(9)
                    if board.grid[r][c] != EMPTY]
        # 50/50 YES/NO: three uniformly-chosen kinds would be 2/3 NO, and a
        # model that always answers NO would score 0.67.
        no_pool = ([("illegal_empty", illegal_empty)] if illegal_empty else []) + \
                  ([("occupied", occupied)] if occupied else [])
        if legal and (rng.random() < 0.5 or not no_pool):
            kind, p, gold = "legal", rng.choice(sorted(legal)), "YES"
        elif no_pool:
            kind, pool = rng.choice(no_pool)
            p, gold = rng.choice(pool), "NO"
        else:
            return None
        return Task(
            "legality",
            f"{board.render_ascii()}\n\nIs {p} a legal move for {full_name(color)} right "
            f"now? Answer YES or NO.",
            gold,
            meta=dict(kind=kind, point=p),
            gold=gold,
        )

    def grade(task, ans):
        return dict(ok=_yes_no(ans) == task.gold, pred=_yes_no(ans))

    return build, grade


# ---- legal move set (no valid list given) — the F1 gate ------------------
@register("legal_moves")
def _legal_moves():
    def build(board, color, rng, **_):
        legal = legal_moves(board, color)
        if not legal:
            return None
        return Task(
            "legal_moves",
            f"{board.render_ascii()}\n\nList every legal move for {full_name(color)} right "
            f"now, comma-separated, in row order from row 1. Do not list occupied points, "
            f"suicides or the ko point.",
            ", ".join(legal),
            meta=dict(n=len(legal)),
            gold=set(legal),
        )

    def grade(task, ans):
        pred = set(_coords(ans))
        return dict(ok=pred == task.gold, f1=_f1(pred, task.gold),
                    n_pred=len(pred), n_gold=len(task.gold))

    return build, grade


# ---- next state ----------------------------------------------------------
@register("next_state")
def _next_state():
    def build(board, color, rng, **_):
        legal = legal_moves(board, color)
        if not legal:
            return None
        # half the questions on capturing moves, so the task actually exercises
        # capture arithmetic instead of "copy the board and add one stone"
        caps = sorted(capture_moves(board, color))
        mv = rng.choice(caps) if (caps and rng.random() < 0.5) else rng.choice(legal)
        nb, captured = next_state(board, color, mv)
        rows = "\n".join(nb.render_ascii().split("\n")[2:])
        cap_line = ",".join(captured) if captured else "NONE"
        return Task(
            "next_state",
            f"{board.render_ascii()}\n\n{full_name(color)} plays {mv}. Give the resulting "
            f"board as the nine rows from 9 down to 1 in the same format, then a final "
            f"line 'CAPTURED: <coordinates, comma-separated, or NONE>'.",
            f"{rows}\nCAPTURED: {cap_line}",
            meta=dict(move=mv, n_captured=len(captured)),
            gold=(tuple(_rows_of(rows)), frozenset(captured)),
        )

    def grade(task, ans):
        gold_rows, gold_cap = task.gold
        pred_rows = tuple(_rows_of(ans))
        m = re.search(r"CAPTURED:\s*(.*)", ans, re.IGNORECASE)
        cap_txt = m.group(1) if m else ""
        pred_cap = frozenset() if "NONE" in cap_txt.upper() else frozenset(_coords(cap_txt))
        board_ok = pred_rows == gold_rows
        cap_ok = pred_cap == gold_cap
        return dict(ok=board_ok and cap_ok, board_ok=board_ok, captured_ok=cap_ok)

    return build, grade


def _rows_of(text: str) -> List[str]:
    """[(row, cells)] normalised, in the order 9..1, from any rendering."""
    found = {}
    for r, cells in ROW_RE.findall(text):
        found[int(r)] = " ".join(cells.split())
    return [f"{r} {found[r]}" for r in range(9, 0, -1) if r in found]


# ---- true eye ------------------------------------------------------------
@register("true_eye")
def _true_eye():
    def build(board, color, rng, **_):
        eyes = true_eyes(board, color)
        if not eyes:
            # Asking only about boards with no eye at all would make the task
            # "answer NO" — most positions have none.
            return None
        non_eyes = [p for p in empty_points(board) if p not in set(eyes)]
        p, gold = ((rng.choice(eyes), "YES") if (rng.random() < 0.5 or not non_eyes)
                   else (rng.choice(non_eyes), "NO"))
        return Task(
            "true_eye",
            f"{board.render_ascii()}\n\nIs {p} a true eye for {full_name(color)}? A true eye "
            f"is an empty point whose four orthogonal neighbours are all {full_name(color)} "
            f"stones and whose diagonals are not controlled by the opponent. Answer YES or NO.",
            gold,
            meta=dict(point=p),
            gold=gold,
        )

    def grade(task, ans):
        return dict(ok=_yes_no(ans) == task.gold, pred=_yes_no(ans))

    return build, grade


# ---- ko ------------------------------------------------------------------
@register("ko")
def _ko():
    def build(board, color, rng, **_):
        ko = ko_coord(board)
        return Task(
            "ko",
            f"{board.render_ascii()}\n\nLast moves: {board.render_history()}\n\n"
            f"Which point may {full_name(color)} not play because of the ko rule? Answer "
            f"with one coordinate, or NONE.",
            ko or "NONE",
            meta=dict(has_ko=bool(ko)),
            gold=ko,
        )

    def grade(task, ans):
        got = _coords(ans)
        if task.gold is None:
            return dict(ok="NONE" in ans.upper() and not got)
        return dict(ok=bool(got) and got[0] == task.gold, pred=got[:1])

    return build, grade


# ---- should this player pass --------------------------------------------
@register("should_pass")
def _should_pass():
    def build(board, color, rng, should_pass=None, **_):
        """`should_pass` is supplied by the caller (KataGo's pass policy >= 0.5,
        or "no move gains score"); without it the task cannot be built."""
        if should_pass is None:
            return None
        gold = "YES" if should_pass else "NO"
        return Task(
            "should_pass",
            f"{board.render_ascii()}\n\nLast moves: {board.render_history()}\n\n"
            f"Is passing the right decision for {full_name(color)} here — is there no move "
            f"left that gains anything? Answer YES or NO.",
            gold,
            meta=dict(),
            gold=gold,
        )

    def grade(task, ans):
        return dict(ok=_yes_no(ans) == task.gold, pred=_yes_no(ans))

    return build, grade


PROBE_TASKS = ["liberties", "atari_list", "capture", "legality", "legal_moves", "next_state"]
SFT_TASKS = ["next_state", "groups", "liberties", "atari_list", "capture", "escape",
             "legal_moves", "legality", "true_eye", "ko", "should_pass"]


def build_task(name: str, board, color, rng, **extra) -> Optional[Task]:
    return SPECS[name].build(board, color, rng, **extra)


def grade_task(task: Task, model_text: str) -> Dict:
    return SPECS[task.name].grade(task, answer_body(model_text))


def messages_for(task: Task) -> List[Dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": task.question}]
