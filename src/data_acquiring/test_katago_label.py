"""Schema test for KataGo-labelled positions.

    python src/data_acquiring/test_katago_label.py data/labels_v6/chunk_00000.jsonl

Labels are the input to every reward and every metric in the generation, and a
schema drift here would be invisible until a training curve went flat. This
checks the file the way `test_reward_v5.py` checks the reward: on the CPU, with
no GPU and no KataGo, against the v5 schema the whole stack already speaks.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "src", "model_training"))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

import reward_v5  # noqa: E402
import reward_v6  # noqa: E402
from board_utils import board_from_row, legal_moves  # noqa: E402
from play_v6 import build_completion, build_user_prompt  # noqa: E402

COLS = "ABCDEFGHJ"
ALL_COORDS = {f"{c}{r}" for c in COLS for r in range(1, 10)} | {"PASS"}

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(f"{name} {detail}".strip())


def test_rows(rows):
    check("file is not empty", bool(rows))
    n_pv = n_own = n_searched = 0
    for i, row in enumerate(rows):
        ev = row.get("katago_evals")
        if not isinstance(ev, dict):
            check(f"row {i} has katago_evals", False)
            continue
        if i == 0:
            check("every point is present", set(ev) == ALL_COORDS,
                  f"missing {sorted(ALL_COORDS - set(ev))[:5]}")
            check("root winrate present", isinstance(row.get("root_winrate"), float))
            check("root scoreLead present", isinstance(row.get("root_scoreLead"), float))
            check("pass policy present", row.get("pass_policy") is not None)
        board = board_from_row(row) if (row.get("moves") or row.get("board")) else None
        legal = set(legal_moves(board, row["to_move"])) if board else None
        for coord, m in ev.items():
            if m.get("policy") is None:
                check(f"row {i} {coord} has a policy", False)
                break
            if board is not None and coord != "PASS" and m["policy"] >= 0:
                if coord not in legal:
                    check(f"row {i}: policy >= 0 only on legal points", False,
                          f"{coord} policy {m['policy']}")
                    break
            if m.get("scoreLead") is not None:
                n_searched += 1
            if m.get("pv"):
                n_pv += 1
        pol = [m["policy"] for m in ev.values() if m["policy"] >= 0]
        check(f"row {i}: policy sums to 1", abs(sum(pol) - 1.0) < 0.02, f"{sum(pol):.3f}")
        if row.get("ownership"):
            n_own += 1
            check(f"row {i}: ownership has 81 points", len(row["ownership"]) == 81)
        if len(FAILED) > 5:
            break
    check("some moves were searched", n_searched > 0)
    check("principal variations were kept", n_pv > 0)
    check("ownership was requested", n_own > 0)


def test_rewards_consume_it(rows):
    row = rows[0]
    ev = row["katago_evals"]
    check("v5 core reward runs on the labels",
          isinstance(reward_v5.composite_core("D4", ev, row.get("root_winrate")), float))
    if not row.get("moves"):
        return
    board = board_from_row(row)
    color = row["to_move"]
    prompt = build_user_prompt(board, color)
    best = max((c for c, m in ev.items()
                if m["policy"] is not None and m["policy"] >= 0
                and (c == "PASS" or c in set(legal_moves(board, color)))),
               key=lambda c: ev[c]["policy"])
    completion = build_completion(board, color, ev, row.get("root_scoreLead"), best)
    parts = reward_v6.total_reward(prompt, completion, ev)
    check("v6 reward runs on the labels", isinstance(parts["total"], float))
    check("the KataGo top move earns the top tier",
          abs(parts["tier"] - reward_v6.W_TIER) < 1e-9, str(parts))
    check("the engine-derived block earns the full process term",
          abs(parts["process"] - reward_v6.W_PROCESS) < 1e-9, str(parts))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/labels_v6/chunk_00000.jsonl"
    if not os.path.exists(path):
        print(f"usage: {sys.argv[0]} <labelled.jsonl>   (missing: {path})")
        return 2
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    test_rows(rows)
    test_rewards_consume_it(rows)
    for f_ in FAILED:
        print(f"FAIL  {f_}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed  ({len(rows)} rows from {path})")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
