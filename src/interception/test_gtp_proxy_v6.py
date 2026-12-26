#!/usr/bin/env python3
"""Check that gtp_proxy_v6 sends exactly the prompt the v6 model was trained on.

Plays random legal games through the C++ proxy and the Python engine side by
side and compares, before every move, the system prompt and the user prompt byte
for byte. Random play is dense in captures and ko, which is where two rule
implementations drift apart. No model or GPU needed.

    g++ -std=c++17 -O2 -o tools/bin/gtp_proxy_v6 src/interception/gtp_proxy_v6.cpp -lpthread
    python src/interception/test_gtp_proxy_v6.py tools/bin/gtp_proxy_v6
"""
import json
import os
import random
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from llm_gtp import Board  # noqa: E402
from play_v6 import SYSTEM_PROMPT_V6, build_user_prompt  # noqa: E402
from twogtp import GTPEngine  # noqa: E402

GAMES, MAX_MOVES = 100, 120


def main() -> int:
    proxy = GTPEngine(os.path.abspath(sys.argv[1]), "proxy")
    rng = random.Random(7)
    prompts = captures = kos = suicides = 0
    for game in range(GAMES):
        proxy.send("clear_board")
        board = Board()
        for ply in range(MAX_MOVES):
            color = "BW"[ply % 2]
            got = json.loads(proxy.send(f"showprompt {color}"))
            want = {"system": SYSTEM_PROMPT_V6, "user": build_user_prompt(board, color)}
            if got != want:
                print(f"MISMATCH game {game} ply {ply}\n--- proxy\n{got}\n--- python\n{want}")
                return 1
            prompts += 1
            kos += board.ko_point is not None
            legal = board.valid_coords(color)
            suicides += len(board.valid_coords()) - len(legal) - (board.ko_point is not None)
            move = "pass" if not legal or rng.random() < 0.02 else rng.choice(legal)
            stones = sum(cell != "." for row in board.grid for cell in row)
            assert board.play(color, move, strict=True)
            captures += sum(cell != "." for row in board.grid for cell in row) < stones + (move != "pass")
            proxy.send(f"play {color} {move}")
    proxy.close()
    print(f"OK: {prompts} prompts identical over {GAMES} games "
          f"({captures} captures, {kos} ko positions, {suicides} suicide points excluded)")
    assert captures and kos and suicides, "the random games never exercised a rule"
    return 0


if __name__ == "__main__":
    sys.exit(main())
