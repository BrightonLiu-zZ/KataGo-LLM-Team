"""CPU unit tests for the v6 reward (no torch, no GPU):

    python src/model_training/test_reward_v6.py

What matters here is that the reward cannot be gamed by text that the engine
would reject, and that a correct completion is worth strictly more than a
plausible-looking wrong one — the property v5's reasoning layer did not have.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

import reward_v6 as R  # noqa: E402
from board_utils import board_from_ascii  # noqa: E402
from play_v6 import build_completion, build_user_prompt  # noqa: E402

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(f"{name} {detail}".strip())


BOARD = """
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

board = board_from_ascii(BOARD)
PROMPT = build_user_prompt(board, "B")
# a small hand-made eval table: D3 (the capture) is top-1, E3 top-3, A1 far down
EVALS = {
    "D3": {"policy": 0.60, "winrate": 0.7, "scoreLead": 8.0},
    "E3": {"policy": 0.20, "winrate": 0.6, "scoreLead": 5.0},
    "C6": {"policy": 0.10, "winrate": 0.55, "scoreLead": 3.0},
    "F5": {"policy": 0.05, "winrate": 0.5, "scoreLead": 1.0},
    "G7": {"policy": 0.03, "winrate": 0.5, "scoreLead": 0.5},
    "H2": {"policy": 0.01, "winrate": 0.5, "scoreLead": 0.2},
    "J9": {"policy": 0.005, "winrate": 0.5, "scoreLead": 0.1},
    "A9": {"policy": 0.004, "winrate": 0.5, "scoreLead": 0.0},
    "B9": {"policy": 0.003, "winrate": 0.5, "scoreLead": 0.0},
    "C9": {"policy": 0.002, "winrate": 0.5, "scoreLead": 0.0},
    "D9": {"policy": 0.0015, "winrate": 0.5, "scoreLead": 0.0},
    "A1": {"policy": 0.001, "winrate": 0.4, "scoreLead": -2.0},
    "C3": {"policy": -1.0, "winrate": None, "scoreLead": None},   # occupied
    "PASS": {"policy": 0.0005, "winrate": 0.3, "scoreLead": -5.0},
}

GOOD = build_completion(board, "B", EVALS, 3.0, "D3")


def test_position_parsing():
    pos = R.position_of(PROMPT)
    check("prompt parses to a position", pos is not None)
    check("side to move parsed", pos and pos[1] == "B")
    check("legal set excludes occupied", "C3" not in R.legal_set(PROMPT))
    check("legal set includes the capture", "D3" in R.legal_set(PROMPT))
    templated = ("<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\n"
                 + PROMPT + "<|im_end|>\n<|im_start|>assistant\n")
    check("chat-templated prompt still parses", R.position_of(templated) is not None)


def test_layers():
    check("format pays for the full template", R.format_reward(GOOD) == R.W_FORMAT)
    check("format pays nothing without the fields",
          R.format_reward("REASONING: I like D3.\nMOVE: D3") == 0.0)
    check("legality pays for a legal move", R.legality_reward(PROMPT, "D3") == R.W_LEGALITY)
    check("legality pays nothing for an occupied point",
          R.legality_reward(PROMPT, "C3") == 0.0)
    check("legality pays for PASS", R.legality_reward(PROMPT, "PASS") == R.W_LEGALITY)
    check("tier 1.0 for the top move", R.tier_reward(PROMPT, "D3", EVALS) == R.W_TIER)
    check("tier 0.8 for top-3", abs(R.tier_reward(PROMPT, "C6", EVALS) - R.W_TIER * 0.8) < 1e-9)
    check("tier 0.6 for top-10", abs(R.tier_reward(PROMPT, "J9", EVALS) - R.W_TIER * 0.6) < 1e-9)
    # Past the top-10 ladder the tier ramps down by policy rank instead of
    # paying one flat constant (13 legal points in EVALS, so ranks 11/12/13).
    t11 = R.tier_reward(PROMPT, "D9", EVALS)
    t12 = R.tier_reward(PROMPT, "A1", EVALS)
    t13 = R.tier_reward(PROMPT, "PASS", EVALS)
    check("tail joins the ladder from below", 0.0 < t11 < R.W_TIER * 0.4)
    check("tail is strictly decreasing in rank", t11 > t12 > t13)
    check("worst legal move earns no tier", abs(t13) < 1e-9)
    check("tail value matches the rank ramp",
          abs(t12 - R.W_TIER * 0.4 * (13 - 12) / (13 - 10)) < 1e-9)
    check("a tail move still beats an illegal one on the total",
          R.tier_reward(PROMPT, "A1", EVALS) + R.legality_reward(PROMPT, "A1")
          > R.tier_reward(PROMPT, "C3", EVALS) + R.legality_reward(PROMPT, "C3"))
    check("tier 0 for an illegal move", R.tier_reward(PROMPT, "C3", EVALS) == 0.0)


def test_process_term():
    check("process rewards the engine-derived block",
          abs(R.process_reward(PROMPT, GOOD) - R.W_PROCESS) < 1e-9,
          str(R.process_reward(PROMPT, GOOD)))
    hallucinated = GOOD.replace("GROUPS:", "GROUPS: B{A1,A2}=9", 1)
    check("process punishes an invented group",
          R.process_reward(PROMPT, hallucinated) < R.process_reward(PROMPT, GOOD))
    wrong_libs = GOOD.replace("W{C3}=1", "W{C3}=4")
    check("process punishes a wrong liberty count",
          R.process_reward(PROMPT, wrong_libs) < R.process_reward(PROMPT, GOOD))
    missed = GOOD.replace(
        [ln for ln in GOOD.split("\n") if ln.startswith("THREATS:")][0],
        "THREATS: own groups safe")
    check("process punishes 'safe' while a group is in atari",
          R.process_reward(PROMPT, missed) < R.process_reward(PROMPT, GOOD),
          f"{R.process_reward(PROMPT, missed):.3f} vs {R.process_reward(PROMPT, GOOD):.3f}")
    check("a false 'safe' costs the whole threats half",
          abs(R.process_reward(PROMPT, missed)) < 1e-9)
    check("omitting the block scores zero, neither bonus nor penalty",
          R.process_reward(PROMPT, "REASONING:\nMOVE: D3") == 0.0)
    check("the process term stays inside its band",
          all(-R.W_PROCESS - 1e-9 <= R.process_reward(PROMPT, c) <= R.W_PROCESS + 1e-9
              for c in (GOOD, hallucinated, wrong_libs, missed, "nothing")))


def test_totals_are_ordered():
    good = R.total_reward(PROMPT, GOOD, EVALS)["total"]
    ok_move_no_block = R.total_reward(PROMPT, "REASONING:\nMOVE: D3", EVALS)["total"]
    bad_move = R.total_reward(PROMPT, build_completion(board, "B", EVALS, 3.0, "A1"),
                              EVALS)["total"]
    illegal = R.total_reward(PROMPT, build_completion(board, "B", EVALS, 3.0, "D3")
                             .replace("MOVE: D3", "MOVE: C3"), EVALS)["total"]
    nothing = R.total_reward(PROMPT, "I think I will play somewhere.", EVALS)["total"]
    check("best completion scores highest", good > ok_move_no_block > bad_move > illegal > nothing,
          f"{good:.3f} > {ok_move_no_block:.3f} > {bad_move:.3f} > {illegal:.3f} > {nothing:.3f}")
    check("total is bounded by 1.1", good <= 1.1 + 1e-9, f"{good}")
    check("empty answer scores 0", nothing == 0.0)


def test_score_loss_switch():
    check("no penalty for the best move",
          R.score_loss_penalty("D3", EVALS) == 0.0)
    check("penalty grows with the score given up",
          R.score_loss_penalty("A1", EVALS) < R.score_loss_penalty("E3", EVALS) < 0)
    check("penalty is capped",
          R.score_loss_penalty("PASS", EVALS) >= -R.SCORE_LOSS_WEIGHT)
    with_switch = R.total_reward(PROMPT, GOOD, EVALS, score_loss=True)
    check("switch adds a component", "score_loss" in with_switch)
    check("switch does not change a perfect move's total",
          abs(with_switch["total"] - R.total_reward(PROMPT, GOOD, EVALS)["total"]) < 1e-9)


def test_group_helpers():
    check("std of a tied group is zero", R.group_reward_std([0.5] * 16) == 0.0)
    check("std of a varied group is positive", R.group_reward_std([0.1, 0.9]) > 0)
    spans = R.group_spans(["a", "a", "b", "b", "b"])
    check("group spans follow TRL's contiguous layout", spans == [[0, 1], [2, 3, 4]])


def main():
    test_position_parsing()
    test_layers()
    test_process_term()
    test_totals_are_ordered()
    test_score_loss_switch()
    test_group_helpers()
    for f in FAILED:
        print(f"FAIL  {f}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
