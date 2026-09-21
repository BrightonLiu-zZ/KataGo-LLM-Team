"""Engine-derived facts about a 9x9 position — the ground truth for everything
in the v6 generation (ADR 0007).

`llm_gtp.Board` knows the rules (captures, suicide, simple ko, true eyes);
this module turns that into the *statements* the model is asked to make:
groups with liberty counts, atari lists, capture and escape moves, legal-move
sets, next board states, and the GROUPS/THREATS lines of the play template.

One implementation, four consumers — the rule probe (`src/eval/rule_probe.py`),
the rules-SFT generator, the play-SFT generator, and the v6 reward's process
term — so a claim can never be graded against a different notion of "group"
than the one that generated it.

Coordinate order everywhere: row-major from row 1 (bottom), i.e. the order the
training prompt lists "Valid empty coordinates" in.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_gtp import BLACK, BOARD_SIZE, EMPTY, WHITE, Board  # noqa: E402

Point = Tuple[int, int]

COLOR_LETTER = {BLACK: "B", WHITE: "W"}
LETTER_STONE = {"B": BLACK, "W": WHITE}


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------
def stone_of(color: str) -> str:
    """'B'/'b'/'black'/'X' -> BLACK; anything white-ish -> WHITE."""
    c = color.strip().upper()
    if c in (BLACK, "B", "BLACK", "X"):
        return BLACK
    if c in (WHITE, "W", "WHITE", "O"):
        return WHITE
    raise ValueError(f"not a colour: {color!r}")


def letter_of(color: str) -> str:
    return COLOR_LETTER[stone_of(color)]


def opponent(color: str) -> str:
    return WHITE if stone_of(color) == BLACK else BLACK


def board_from_ascii(text: str) -> Board:
    """Parse the 9 board rows out of a rendered board (or a whole prompt)."""
    rows = {}
    for line in text.split("\n"):
        parts = line.split()
        if len(parts) < 10 or not parts[0].isdigit():
            continue
        r = int(parts[0])
        cells = parts[1:10]
        if r < 1 or r > BOARD_SIZE or any(c not in (EMPTY, BLACK, WHITE) for c in cells):
            continue
        rows[r] = cells
    if len(rows) != BOARD_SIZE:
        raise ValueError(f"expected {BOARD_SIZE} board rows, parsed {len(rows)}")
    b = Board()
    for r, cells in rows.items():
        for c, v in enumerate(cells):
            b.grid[r - 1][c] = v
    return b


PLAYER_MARK = "Player to move:"


def player_from_prompt(prompt: str) -> str:
    """The stone of the side to move, read off the v4/v5 training prompt."""
    for line in prompt.split("\n"):
        if PLAYER_MARK in line:
            tail = line.split(PLAYER_MARK, 1)[1].strip()
            return stone_of(tail.split(".")[0].strip())
    raise ValueError("prompt does not say who is to move")


def board_from_prompt(prompt: str) -> Tuple[Board, str]:
    """(board, side-to-move stone) from a v4/v5 user prompt.

    The prompt carries no ko information, so `board.ko_point` stays None: a
    position restored this way can call a ko recapture legal. Positions built
    by replaying moves (gen_positions_v6.py) do not have that gap.
    """
    return board_from_ascii(prompt), player_from_prompt(prompt)


def board_from_moves(moves: Sequence[Sequence[str]]) -> Board:
    """Replay [["B","D4"], ["W","pass"], ...] — keeps ko state correct."""
    b = Board()
    for color, mv in moves:
        b.play(color, mv, strict=False)
    return b


def board_from_row(row: dict) -> Board:
    """Restore a position from a v6 position row without replaying the game.

    Rows carry the rendered board, the move list and the ko point, because
    replaying every prefix of every game is quadratic: 3,500 self-play games of
    80 moves would mean ~11 million `Board.play` calls (each of which deep-
    copies the grid twice) before a single training example exists.
    """
    if row.get("board"):
        b = board_from_ascii(row["board"])
        if row.get("moves"):
            b.history = [(c, m) for c, m in row["moves"]]
        if row.get("ko"):
            b.ko_point = point(row["ko"])
        return b
    return board_from_moves(row["moves"] or [])


# --------------------------------------------------------------------------
# coordinates
# --------------------------------------------------------------------------
def coord(pt: Point) -> str:
    return Board.coord_str(pt[0], pt[1])


def point(c: str) -> Point:
    pt = Board.parse_coord(c)
    if pt is None:
        raise ValueError(f"not a 9x9 coordinate: {c!r}")
    return pt


def sort_coords(coords) -> List[str]:
    """Row-major from row 1 — the training prompt's order."""
    return sorted(set(coords), key=lambda c: (point(c)[0], point(c)[1]))


def all_points() -> List[Point]:
    return [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)]


# --------------------------------------------------------------------------
# groups
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Group:
    color: str            # "B" / "W"
    stones: Tuple[str, ...]   # sorted coordinates
    liberties: Tuple[str, ...]  # sorted coordinates

    @property
    def n_liberties(self) -> int:
        return len(self.liberties)

    @property
    def in_atari(self) -> bool:
        return len(self.liberties) == 1

    def render(self) -> str:
        """`B{D4,E4}=3` — the GROUPS field of the v6 play template."""
        return f"{self.color}{{{','.join(self.stones)}}}={self.n_liberties}"


def _group_at(board: Board, r: int, c: int) -> Tuple[List[Point], List[Point]]:
    stone = board.grid[r][c]
    stack, seen, libs = [(r, c)], {(r, c)}, set()
    while stack:
        cr, cc = stack.pop()
        for nr, nc in board._neighbors(cr, cc):
            v = board.grid[nr][nc]
            if v == EMPTY:
                libs.add((nr, nc))
            elif v == stone and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return sorted(seen), sorted(libs)


def all_groups(board: Board, color: Optional[str] = None) -> List[Group]:
    """Every group on the board, ordered by its first stone (row-major)."""
    want = stone_of(color) if color else None
    seen: set = set()
    out: List[Group] = []
    for r, c in all_points():
        v = board.grid[r][c]
        if v == EMPTY or (r, c) in seen:
            continue
        stones, libs = _group_at(board, r, c)
        seen.update(stones)
        if want and v != want:
            continue
        out.append(Group(COLOR_LETTER[v],
                         tuple(sort_coords(coord(p) for p in stones)),
                         tuple(sort_coords(coord(p) for p in libs))))
    out.sort(key=lambda g: (point(g.stones[0])[0], point(g.stones[0])[1]))
    return out


def group_containing(board: Board, c: str) -> Optional[Group]:
    r, cc = point(c)
    if board.grid[r][cc] == EMPTY:
        return None
    stones, libs = _group_at(board, r, cc)
    return Group(COLOR_LETTER[board.grid[r][cc]],
                 tuple(sort_coords(coord(p) for p in stones)),
                 tuple(sort_coords(coord(p) for p in libs)))


def groups_in_atari(board: Board, color: Optional[str] = None) -> List[Group]:
    return [g for g in all_groups(board, color) if g.in_atari]


# --------------------------------------------------------------------------
# moves
# --------------------------------------------------------------------------
def legal_moves(board: Board, color: str) -> List[str]:
    """Every empty point that is not suicide and not the ko point."""
    return board.valid_coords(letter_of(color))


def empty_points(board: Board) -> List[str]:
    return board.valid_coords(None)


def next_state(board: Board, color: str, move: str) -> Tuple[Board, List[str]]:
    """Apply `move` on a copy. Returns (new board, captured coordinates).

    Raises ValueError for an illegal move — callers that want a verdict should
    ask `board.is_legal` first.
    """
    stone = stone_of(color)
    nb = Board()
    nb.grid = [row[:] for row in board.grid]
    nb.history = list(board.history)
    nb.ko_point = board.ko_point
    if move.strip().lower() == "pass":
        nb.play(letter_of(color), "pass")
        return nb, []
    if not board.is_legal(letter_of(color), move):
        raise ValueError(f"illegal move {move} for {letter_of(color)}")
    opp = opponent(stone)
    before = {p for p in all_points() if board.grid[p[0]][p[1]] == opp}
    nb.play(letter_of(color), move, strict=True)
    after = {p for p in all_points() if nb.grid[p[0]][p[1]] == opp}
    return nb, sort_coords(coord(p) for p in before - after)


def capture_moves(board: Board, color: str) -> Dict[str, List[str]]:
    """{move: captured stones} for every move that captures right now."""
    stone = stone_of(color)
    out: Dict[str, List[str]] = {}
    for g in all_groups(board, opponent(stone)):
        if not g.in_atari:
            continue
        mv = g.liberties[0]
        if not board.is_legal(letter_of(color), mv):
            continue
        _, captured = next_state(board, color, mv)
        if captured:
            out.setdefault(mv, [])
            out[mv] = sort_coords(out[mv] + captured)
    return dict(sorted(out.items(), key=lambda kv: (point(kv[0])[0], point(kv[0])[1])))


def escape_moves(board: Board, color: str, group: Optional[Group] = None) -> Dict[str, List[str]]:
    """{move: stones saved} — moves that lift one of `color`'s atari groups out
    of atari, either by extending (its own liberty) or by capturing.

    A move counts as an escape when, after it is played, the stones of the
    threatened group are still on the board with >= 2 liberties.
    """
    stone = stone_of(color)
    targets = [group] if group else groups_in_atari(board, stone)
    out: Dict[str, List[str]] = {}
    for g in targets:
        candidates = set(g.liberties)
        candidates.update(capture_moves(board, color).keys())
        for mv in candidates:
            if not board.is_legal(letter_of(color), mv):
                continue
            nb, _ = next_state(board, color, mv)
            after = group_containing(nb, g.stones[0])
            if after is None or after.color != g.color:
                continue  # the group died anyway
            if after.n_liberties >= 2:
                out.setdefault(mv, [])
                out[mv] = sort_coords(list(out[mv]) + list(g.stones))
    return dict(sorted(out.items(), key=lambda kv: (point(kv[0])[0], point(kv[0])[1])))


def true_eyes(board: Board, color: str) -> List[str]:
    letter = letter_of(color)
    return sort_coords(p for p in empty_points(board) if board.is_own_true_eye(letter, p))


def ko_coord(board: Board) -> Optional[str]:
    return coord(board.ko_point) if board.ko_point else None


# --------------------------------------------------------------------------
# the v6 play template's verifiable fields
# --------------------------------------------------------------------------
def render_groups(board: Board, max_groups: Optional[int] = None) -> str:
    """`B{D4,E4}=3 B{G7}=4 W{C3}=1` — every group, in board order.

    With `max_groups`, the groups with the fewest liberties are kept (the ones
    that matter tactically) and the rest are summarised as `+N more`.
    """
    gs = all_groups(board)
    if max_groups is not None and len(gs) > max_groups:
        keep = sorted(gs, key=lambda g: (g.n_liberties, point(g.stones[0])))[:max_groups]
        keep_set = {g.stones for g in keep}
        kept = [g for g in gs if g.stones in keep_set]
        return " ".join(g.render() for g in kept) + f" +{len(gs) - len(kept)} more"
    return " ".join(g.render() for g in gs) if gs else "none"


def render_threats(board: Board, color: str) -> str:
    """`W{C3} in atari -> capture at B3 | own groups safe` (ADR 0007)."""
    stone = stone_of(color)
    parts = []
    caps = capture_moves(board, color)
    for g in groups_in_atari(board, opponent(stone)):
        mv = g.liberties[0]
        if mv in caps:
            parts.append(f"{g.color}{{{','.join(g.stones)}}} in atari -> capture at {mv}")
        else:
            parts.append(f"{g.color}{{{','.join(g.stones)}}} in atari -> {mv} is not playable")
    own = groups_in_atari(board, stone)
    if own:
        esc = escape_moves(board, color)
        for g in own:
            moves = [m for m, saved in esc.items() if set(g.stones) & set(saved)]
            if moves:
                parts.append(f"{g.color}{{{','.join(g.stones)}}} in atari -> escape at "
                             f"{','.join(sort_coords(moves)[:3])}")
            else:
                parts.append(f"{g.color}{{{','.join(g.stones)}}} in atari -> cannot escape")
    else:
        parts.append("own groups safe")
    return " | ".join(parts)


# --------------------------------------------------------------------------
# symmetry / dedup
# --------------------------------------------------------------------------
def _transform(grid: List[List[str]], k: int) -> List[List[str]]:
    g = [row[:] for row in grid]
    if k & 4:  # transpose
        g = [list(col) for col in zip(*g)]
    if k & 1:  # flip rows
        g = g[::-1]
    if k & 2:  # flip cols
        g = [row[::-1] for row in g]
    return g


def grid_key(grid: List[List[str]]) -> str:
    return "".join("".join(row) for row in grid)


def canonical_key(board: Board, color: str) -> str:
    """Key for dedup: the lexicographically smallest of the 8 symmetries of the
    board, with the side to move appended. Colour is NOT normalised — a
    position with Black to move and its colour-swap are different training
    items (the v3 augmentation already produced both)."""
    best = min(grid_key(_transform(board.grid, k)) for k in range(8))
    return f"{best}|{letter_of(color)}"
