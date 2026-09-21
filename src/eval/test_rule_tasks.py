"""CPU unit tests for the v6 engine helpers and rule tasks.

Run anywhere (no GPU, no torch):  python src/eval/test_rule_tasks.py

The important property is the round trip: for every task, the *reference*
answer that the SFT generator will write must be graded correct by the same
grader the probe uses. If that ever breaks, exp06a is trained on one format and
measured on another — the failure mode that would be invisible in the loss.
"""
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import (  # noqa: E402
    all_groups, board_from_ascii, board_from_prompt, canonical_key, capture_moves,
    empty_points, escape_moves, groups_in_atari, ko_coord, legal_moves, next_state,
    render_groups, render_threats, true_eyes,
)
from llm_gtp import EMPTY, Board  # noqa: E402
from rule_tasks import (  # noqa: E402
    SFT_TASKS, answer_body, build_task, grade_task,
)

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(f"{name} {detail}".strip())


ATARI_BOARD = """
   A B C D E F G H J
 9 . . . . . . . . .
 8 . . . . . . . . .
 7 . . . . . . . . .
 6 . . . . . . . . .
 5 . . . . . . . . .
 4 . . X . . . . . .
 3 . X O . . . . . .
 2 . . X . . . . . .
 1 . . . . . . . . .
"""

CORNER_SUICIDE = """
   A B C D E F G H J
 9 . X . . . . . . .
 8 X . . . . . . . .
 7 . . . . . . . . .
 6 . . . . . . . . .
 5 . . . . . . . . .
 4 . . . . . . . . .
 3 . . . . . . . . .
 2 . . . . . . . . .
 1 . . . . . . . . .
"""


def test_engine_basics():
    b = board_from_ascii(ATARI_BOARD)
    check("groups count", len(all_groups(b)) == 4, str(render_groups(b)))
    check("atari found", [g.stones for g in groups_in_atari(b)] == [("C3",)])
    check("capture move", capture_moves(b, "B") == {"D3": ["C3"]})
    check("escape move", escape_moves(b, "W") == {"D3": ["C3"]})
    nb, cap = next_state(b, "B", "D3")
    check("capture removes stone", cap == ["C3"] and nb.grid[2][2] == EMPTY)
    check("captured point becomes an eye", true_eyes(nb, "B") == ["C3"])
    check("threats text", render_threats(b, "B") ==
          "W{C3} in atari -> capture at D3 | own groups safe", render_threats(b, "B"))

    s = board_from_ascii(CORNER_SUICIDE)
    check("suicide is illegal", not s.is_legal("W", "A9"))
    check("suicide excluded from legal set", "A9" not in legal_moves(s, "W"))
    check("suicide is a legal point for the other colour", s.is_legal("B", "A9"))
    check("empties minus suicide",
          len(legal_moves(s, "W")) == len(empty_points(s)) - 1)


def test_ko():
    # standard ko shape: Black captures the lone white stone at E5, after which
    # White may not retake at E5 immediately.
    b2 = board_from_ascii("""
   A B C D E F G H J
 9 . . . . . . . . .
 8 . . . . . . . . .
 7 . . . . . . . . .
 6 . . . . X O . . .
 5 . . . X O . O . .
 4 . . . . X O . . .
 3 . . . . . . . . .
 2 . . . . . . . . .
 1 . . . . . . . . .
""")
    nb, cap = next_state(b2, "B", "F5")
    check("ko capture", cap == ["E5"], str(cap))
    check("ko point recorded", ko_coord(nb) == "E5", str(ko_coord(nb)))
    check("ko recapture illegal", "E5" not in legal_moves(nb, "W"))


def test_symmetry_key():
    b = board_from_ascii(ATARI_BOARD)
    keys = set()
    for k in range(8):
        rot = Board()
        grid = [row[:] for row in b.grid]
        if k & 4:
            grid = [list(col) for col in zip(*grid)]
        if k & 1:
            grid = grid[::-1]
        if k & 2:
            grid = [row[::-1] for row in grid]
        rot.grid = grid
        keys.add(canonical_key(rot, "B"))
    check("all 8 symmetries share one key", len(keys) == 1, str(len(keys)))
    check("colour to move is part of the key",
          canonical_key(b, "B") != canonical_key(b, "W"))


def test_task_round_trip(n_positions=120):
    """Every reference answer must grade as correct."""
    path = os.path.join(_REPO, "data", "eval_positions_v5.jsonl")
    if not os.path.exists(path):
        check("round trip (dataset present)", False, f"{path} missing")
        return
    import json
    rng = random.Random(11)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rng.shuffle(rows)
    built = {t: 0 for t in SFT_TASKS}
    bad = {}
    for row in rows[:n_positions]:
        board, color = board_from_prompt(row["user_prompt"])
        for t in SFT_TASKS:
            extra = {"should_pass": rng.random() < 0.5} if t == "should_pass" else {}
            task = build_task(t, board, color, rng, **extra)
            if task is None:
                continue
            built[t] += 1
            verdict = grade_task(task, f"ANSWER:\n{task.answer}")
            if not verdict["ok"]:
                bad.setdefault(t, (task.question[-160:], task.answer, verdict))
    for t in SFT_TASKS:
        if t == "ko":       # prompts carry no history; ko is only built from replays
            continue
        check(f"round trip {t}", t not in bad and built[t] > 0,
              f"built={built[t]} bad={bad.get(t, '')}")


def test_graders_reject_wrong_answers():
    b = board_from_ascii(ATARI_BOARD)
    rng = random.Random(3)
    t = build_task("liberties", b, "B", rng)
    check("liberties rejects wrong count",
          not grade_task(t, f"ANSWER: {t.gold + 1}")["ok"])
    t = build_task("capture", b, "B", rng)
    check("capture rejects wrong point", not grade_task(t, "ANSWER: A1")["ok"])
    t = build_task("legal_moves", b, "B", rng)
    check("legal_moves rejects a short list", not grade_task(t, "ANSWER: A1, B1")["ok"])
    check("legal_moves F1 is partial, not zero",
          0 < grade_task(t, "ANSWER: A1, B1")["f1"] < 1)
    t = build_task("next_state", b, "B", rng)
    check("next_state rejects the unchanged board",
          not grade_task(t, "ANSWER:\n" + b.render_ascii() + "\nCAPTURED: NONE")["ok"])
    t = build_task("atari_list", b, "B", rng)
    check("atari_list rejects extra groups", not grade_task(t, "ANSWER: C3, A1")["ok"])


def test_answer_body():
    check("answer_body strips thinking",
          answer_body("<think>lots</think>\nANSWER: 4") == "4")
    check("answer_body keeps multi-line tails",
          answer_body("ANSWER:\nrow\nCAPTURED: NONE").endswith("CAPTURED: NONE"))
    check("answer_body falls back to the last line",
          answer_body("the group has\n7") == "7")


def main():
    test_engine_basics()
    test_ko()
    test_symmetry_key()
    test_task_round_trip()
    test_graders_reject_wrong_answers()
    test_answer_body()
    for f in FAILED:
        print(f"FAIL  {f}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
