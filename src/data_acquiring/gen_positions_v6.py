"""Build the v6 position pool (ADR 0007 Stage 0/1).

exp05c was trained on 16,875 human positions blown up 16x by symmetry. Only
32% of them contain an atari at all, so the tactical situations the reward is
about are rare, and every one of them was seen sixteen times. v6 replaces that
with a much larger pool from four sources, tagged in `id`:

  human      the 16,875 identity records of training_data_quality_filtered_v3
             (already labelled at 500 visits; their source SGFs are gone, so
             they cannot be replayed — see docs/RECOVERY-2026-05-06.md)
  selfplay   KataGo policy sampling at 1 visit, temperature 1.0 for the first
             15 moves then 0.5, to two passes or 80 moves
  noisy      the same with 15% uniformly random legal moves injected, so
             atari / capture positions are dense instead of rare
  onpolicy   positions the models' own games reached (OGS logs, ladder SGFs)

Deduplicated by board + side to move under the 8 symmetries, and split by
GAME, never by row — the leakage rule from prepare_v5_split.py.

    python src/data_acquiring/gen_positions_v6.py --selfplay-games 2000 \
        --noisy-games 1500 --out data/positions_v6.jsonl

Output rows (the input schema of katago_label.py):

    {"id": "selfplay-000123-m17", "source": "selfplay", "game": "selfplay-000123",
     "moves": [["B","D4"], ...], "to_move": "W", "split": "train",
     "board": "<ascii>", "n_moves": 17}

`human` rows carry their existing `katago_evals` / `root_winrate` /
`root_scoreLead` and have `moves: null` — nothing to replay.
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
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import (  # noqa: E402
    Board, board_from_prompt, board_from_row, canonical_key, groups_in_atari,
    ko_coord, legal_moves, letter_of,
)
from katago_label import KataGo, policy_to_coords  # noqa: E402

HUMAN_FILE = "data/training_data_quality_filtered_v3.jsonl"
OGS_LOG_DIR = "src/rank_eval/logs/ogs"
SGF_MOVE_RE = re.compile(r";([BW])\[([a-i]{0,2})\]")


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------
def human_positions(path: str = HUMAN_FILE) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            board, color = board_from_prompt(rec["user_prompt"])
            yield dict(id=f"human-{rec['original_id']}", source="human",
                       game=f"human-{rec['original_id'].split('_pos')[0]}",
                       moves=None, to_move=letter_of(color),
                       board=render_grid(board), ko=None,
                       user_prompt=rec["user_prompt"],
                       katago_evals=rec["katago_evals"],
                       root_winrate=rec["root_winrate"],
                       root_scoreLead=rec["root_scoreLead"],
                       label_visits=500, n_moves=None)


def sgf_moves(path: str) -> List[List[str]]:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    out = []
    for color, pt in SGF_MOVE_RE.findall(text):
        if not pt:
            out.append([color, "pass"])
            continue
        c = "ABCDEFGHJ"["abcdefghi".index(pt[0])]
        r = 9 - "abcdefghi".index(pt[1])
        out.append([color, f"{c}{r}"])
    return out


def onpolicy_positions(sgf_dirs: List[str], max_per_game: Optional[int] = None) -> Iterable[dict]:
    for d in sgf_dirs:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".sgf"):
                continue
            moves = sgf_moves(os.path.join(d, name))
            if not moves:
                continue
            game = f"onpolicy-{os.path.splitext(name)[0]}"
            board = Board()
            for i in range(len(moves) + 1):
                if max_per_game and i > max_per_game:
                    break
                yield _row(game, moves[:i], board, "onpolicy")
                if i < len(moves):
                    board.play(moves[i][0], moves[i][1], strict=False)


def render_grid(board: Board) -> str:
    """The board without the "[Current 9x9 Board State]" banner."""
    return "\n".join(board.render_ascii().split("\n")[1:])


def _row(game: str, prefix: List[List[str]], board: Board, source: str) -> dict:
    to_move = "W" if (prefix and prefix[-1][0].upper().startswith("B")) else "B"
    return dict(id=f"{game}-m{len(prefix)}", source=source, game=game,
                moves=[list(m) for m in prefix], to_move=to_move,
                board=render_grid(board), ko=ko_coord(board),
                n_moves=len(prefix))


# --------------------------------------------------------------------------
# KataGo policy self-play
# --------------------------------------------------------------------------
def sample_policy(policy: Dict[str, float], board: Board, color: str,
                  temperature: float, rng: random.Random,
                  noise: float = 0.0) -> str:
    legal = legal_moves(board, color)
    if noise and rng.random() < noise and legal:
        return rng.choice(legal)
    options = [(m, policy.get(m, -1.0)) for m in legal] + [("pass", policy.get("PASS", -1.0))]
    options = [(m, p) for m, p in options if p is not None and p >= 0]
    if not options:
        return "pass"
    if temperature <= 0:
        return max(options, key=lambda kv: kv[1])[0]
    weights = [max(p, 1e-12) ** (1.0 / temperature) for _, p in options]
    total = sum(weights)
    if total <= 0:
        return rng.choice([m for m, _ in options])
    return rng.choices([m for m, _ in options], weights=weights)[0]


def selfplay(engine: KataGo, n_games: int, source: str, noise: float, seed: int,
             komi: float = 7.0, rules: str = "chinese", max_moves: int = 80,
             hot_moves: int = 15, hot_t: float = 1.0, cold_t: float = 0.5,
             batch: int = 64, id_offset: int = 0, log=print) -> Iterable[dict]:
    """Play `n_games` games in lockstep: every ply is one batched KataGo call."""
    rng = random.Random(seed)
    played = 0
    while played < n_games:
        live = []
        for k in range(min(batch, n_games - played)):
            gid = id_offset + played + k
            g = dict(game=f"{source}-{gid:06d}", board=Board(), moves=[],
                     color="B", passes=0, done=False, rows=[])
            g["rows"].append(_row(g["game"], [], g["board"], source))
            live.append(g)
        played += len(live)
        t0 = time.time()
        while any(not g["done"] for g in live):
            active = [g for g in live if not g["done"]]
            queries = [dict(id=str(i), moves=g["moves"], rules=rules, komi=komi,
                            boardXSize=9, boardYSize=9, maxVisits=1,
                            initialPlayer=g["color"], includePolicy=True)
                       for i, g in enumerate(active)]
            responses = engine.analyse(queries)
            for i, g in enumerate(active):
                resp = responses.get(str(i))
                if not resp or "policy" not in resp:
                    g["done"] = True
                    continue
                pol = policy_to_coords(resp["policy"])
                t = hot_t if len(g["moves"]) < hot_moves else cold_t
                mv = sample_policy(pol, g["board"], g["color"], t, rng, noise)
                g["board"].play(g["color"], mv, strict=False)
                g["moves"].append([g["color"], mv])
                g["passes"] = g["passes"] + 1 if mv == "pass" else 0
                g["color"] = "W" if g["color"] == "B" else "B"
                g["rows"].append(_row(g["game"], g["moves"], g["board"], source))
                if g["passes"] >= 2 or len(g["moves"]) >= max_moves:
                    g["done"] = True
        log(f"[gen] {source}: {played}/{n_games} games "
            f"({len(live)} in {time.time() - t0:.1f}s)")
        for g in live:
            yield from g["rows"]


# --------------------------------------------------------------------------
# dedup, split, stats
# --------------------------------------------------------------------------
def board_of(row: dict) -> Board:
    return board_from_row(row)


def dedup_and_split(rows: Iterable[dict], eval_frac: float = 0.02, seed: int = 42,
                    log=print) -> Tuple[List[dict], Dict]:
    seen = set()
    kept: List[dict] = []
    per_source = Counter()
    dropped = 0
    atari = 0
    for row in rows:
        try:
            board = board_of(row)
        except Exception:
            dropped += 1
            continue
        key = canonical_key(board, row["to_move"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        row["has_atari"] = bool(groups_in_atari(board))
        atari += row["has_atari"]
        per_source[row["source"]] += 1
        kept.append(row)

    games = sorted({r["game"] for r in kept})
    rng = random.Random(seed)
    rng.shuffle(games)
    n_eval_games = max(1, int(len(games) * eval_frac))
    heldout = set(games[:n_eval_games])
    for r in kept:
        r["split"] = "eval" if r["game"] in heldout else "train"

    stats = dict(kept=len(kept), duplicates_dropped=dropped,
                 per_source=dict(per_source),
                 atari_fraction=round(atari / max(1, len(kept)), 4),
                 atari_fraction_per_source={
                     s: round(sum(1 for r in kept if r["source"] == s and r["has_atari"])
                              / max(1, per_source[s]), 4) for s in per_source},
                 games=len(games), eval_games=len(heldout),
                 eval_positions=sum(1 for r in kept if r["split"] == "eval"))
    log(f"[gen] {json.dumps(stats, indent=1)}")
    return kept, stats


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/positions_v6.jsonl")
    ap.add_argument("--stats-out", default="data/positions_v6_stats.json")
    ap.add_argument("--selfplay-games", type=int, default=2000)
    ap.add_argument("--noisy-games", type=int, default=1500)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--max-moves", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64, help="games in flight per KataGo call")
    ap.add_argument("--human-file", default=HUMAN_FILE)
    ap.add_argument("--no-human", action="store_true")
    ap.add_argument("--sgf-dirs", default=OGS_LOG_DIR,
                    help="comma-separated dirs of SGFs from the models' own games")
    ap.add_argument("--eval-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--id-offset", type=int, default=0,
                    help="shift the self-play game numbering, so a top-up run "
                         "with a different --seed does not collide with the first")
    ap.add_argument("--shuffle", action="store_true", default=True,
                    help="shuffle the output so a prefix is a random subset "
                         "(katago_label.py --limit labels a prefix)")
    args = ap.parse_args(argv)

    def gen():
        if not args.no_human and os.path.exists(args.human_file):
            yield from human_positions(args.human_file)
        dirs = [d for d in args.sgf_dirs.split(",") if d]
        yield from onpolicy_positions(dirs)
        if args.selfplay_games or args.noisy_games:
            engine = KataGo(visits=1)
            try:
                if args.selfplay_games:
                    yield from selfplay(engine, args.selfplay_games, "selfplay", 0.0,
                                        args.seed, max_moves=args.max_moves,
                                        batch=args.batch, id_offset=args.id_offset)
                if args.noisy_games:
                    yield from selfplay(engine, args.noisy_games, "noisy", args.noise,
                                        args.seed + 1, max_moves=args.max_moves,
                                        batch=args.batch, id_offset=args.id_offset)
            finally:
                engine.close()

    t0 = time.time()
    kept, stats = dedup_and_split(gen(), args.eval_frac, args.seed)
    if args.shuffle:
        random.Random(args.seed).shuffle(kept)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["seconds"] = round(time.time() - t0, 1)
    stats["out"] = args.out
    with open(args.stats_out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
