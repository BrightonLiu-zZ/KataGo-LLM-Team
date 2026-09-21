"""Local strength ladder — the yardstick that replaces OGS while the bots are
parked (ADR 0007; docs/RANK-EVAL-PLAN.md Method B).

Three rungs, all reachable from inside the training container:

  random   uniform random legal move, no own-eye fills (src/rank_eval/random_gtp.py)
  gnugo1   GNU Go 3.8 --level 1
  gnugo10  GNU Go 3.8 --level 10

The generation's primary success criterion is >= 90% vs `random` and >= 50% vs
`gnugo1` over >= 50 games, komi 7, colours alternated.

The LLM side runs **in this process**; the opponents are GTP subprocesses and
the referee (GnuGo, Chinese rules) is opened once per game at scoring time.
Games are played in lockstep so every ply is ONE batched generation across all
running games — sequential play would make a 20-game ladder a multi-hour job
and unusable as a training callback.

    # against a served checkpoint (vLLM handles the concurrency)
    python src/eval/ladder.py --model go-v5c --base-url http://127.0.0.1:8100/v1 \
        --opponent random --games 50 --results docs/eval/ladder_v5c_random.jsonl

    # from a training callback, with the model already in memory
    run_ladder(complete_batch=..., opponent="random", games=20)

Resumable: one JSON line per finished game; re-running the same command skips
the game indices already in the results file, so `jobctl.sh pause ladder`
(SIGTERM) costs at most one batch of games.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from llm_gtp import SYSTEM_PROMPT as SYSTEM_PLAY_V5, Board, extract_move  # noqa: E402
from twogtp import GTPEngine, sgf_of  # noqa: E402

DEFAULT_KOMI = 7.0
MAX_MOVES = 200
BATCH_GAMES = 8          # games in flight; each ply is one batched generation


def gnugo_path() -> str:
    """GnuGo is not in the training image; the binary is copied into the repo
    (`tools/bin/gnugo`, gitignored) so it is reachable from inside the
    container through the /workspace bind mount."""
    for p in (os.environ.get("GNUGO"), os.path.join(_REPO, "tools", "bin", "gnugo"),
              os.path.expanduser("~/.local/bin/gnugo")):
        if p and os.path.exists(p):
            return p
    raise SystemExit(
        "GnuGo not found. Copy it into the repo so the container can see it:\n"
        "  mkdir -p tools/bin && cp ~/.local/bin/gnugo tools/bin/gnugo")


def opponent_command(name: str, seed: int = 0) -> str:
    if name == "random":
        return f"python {os.path.join(_REPO, 'src', 'rank_eval', 'random_gtp.py')} --seed {seed}"
    if name.startswith("gnugo"):
        level = int(name[5:] or 10)
        return f"{gnugo_path()} --mode gtp --level {level} --chinese-rules --capture-all-dead"
    raise SystemExit(f"unknown opponent {name!r} (random | gnugo1 | gnugo10)")


def referee_command() -> str:
    return f"{gnugo_path()} --mode gtp --level 10 --chinese-rules --capture-all-dead"


def score_game(moves: List, komi: float) -> str:
    """Replay into a fresh GnuGo and ask for the area score."""
    ref = GTPEngine(referee_command(), "referee")
    try:
        ref.send("boardsize 9")
        ref.send("clear_board")
        ref.send(f"komi {komi}")
        for color, mv in moves:
            ref.send(f"play {'black' if color == 'B' else 'white'} {mv}")
        return ref.send("final_score").strip()
    finally:
        ref.close()


# --------------------------------------------------------------------------
class Game:
    """One game in flight. The LLM's moves arrive from the batched driver."""

    def __init__(self, idx: int, opponent: str, llm_is_black: bool, komi: float,
                 system_prompt: str, valid_list: str, eye_guard: str,
                 max_moves: int = MAX_MOVES) -> None:
        self.idx = idx
        self.opponent_name = opponent
        self.llm_is_black = llm_is_black
        self.komi = komi
        self.system_prompt = system_prompt
        self.valid_list = valid_list
        self.eye_guard = eye_guard
        self.max_moves = max_moves
        self.board = Board()
        self.moves: List = []
        self.passes = 0
        self.color = "B"
        self.done = False
        self.result = "?"
        self.reason = ""
        self.t0 = time.time()
        self.stats = {"genmoves": 0, "resamples": 0, "eye_guard_hits": 0,
                      "forced_passes": 0, "no_move": 0, "illegal": 0}
        self.opp = GTPEngine(opponent_command(opponent, seed=idx), opponent)
        self.opp.send("boardsize 9")
        self.opp.send("clear_board")
        self.opp.send(f"komi {komi}")

    # ---- turn bookkeeping ----
    @property
    def llm_turn(self) -> bool:
        return (self.color == "B") == self.llm_is_black

    @property
    def llm_color(self) -> str:
        return "B" if self.llm_is_black else "W"

    def _full(self) -> str:
        return "black" if self.color == "B" else "white"

    def messages(self) -> List[Dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.board.build_user_prompt(
                    self.color, self.valid_list)}]

    def _advance(self, mv: str) -> None:
        self.moves.append((self.color, mv))
        self.passes = self.passes + 1 if mv.lower() == "pass" else 0
        if self.passes >= 2:
            self.reason = "two_passes"
            self.finish()
            return
        if len(self.moves) >= self.max_moves:
            self.reason = "max_moves"
            self.finish()
            return
        self.color = "W" if self.color == "B" else "B"

    def play_opponent(self) -> None:
        try:
            mv = self.opp.send(f"genmove {self._full()}").strip()
        except Exception as e:
            self.result, self.reason = "?", f"error: {e}"
            self.finish(score=False)
            return
        if mv.lower() == "resign":
            self.result = self.llm_color + "+Resign"
            self.reason = "opponent_resign"
            self.finish(score=False)
            return
        self.board.play(self._full(), mv, strict=False)
        self._advance(mv)

    def play_llm(self, completions: List[str]) -> None:
        """Take the first legal completion (the guards mirror llm_gtp.py)."""
        self.stats["genmoves"] += 1
        chosen = None
        for text in completions:
            mv = extract_move(text)
            if mv is None:
                self.stats["no_move"] += 1
            elif mv == "pass":
                chosen = "pass"
            elif not self.board.is_legal(self.color, mv):
                self.stats["illegal"] += 1
            elif self.eye_guard == "all" and self.board.is_own_true_eye(self.color, mv):
                self.stats["eye_guard_hits"] += 1
            elif self.eye_guard == "atari" and self.board.fills_own_eye_into_atari(self.color, mv):
                self.stats["eye_guard_hits"] += 1
            else:
                chosen = mv
            if chosen is not None:
                break
            self.stats["resamples"] += 1
        if chosen is None:
            chosen = "pass"
            self.stats["forced_passes"] += 1
        self.board.play(self._full(), chosen, strict=False)
        try:
            self.opp.send(f"play {self._full()} {chosen}")
        except Exception as e:
            self.result, self.reason = "?", f"error: {e}"
            self.finish(score=False)
            return
        self._advance(chosen)

    def finish(self, score: bool = True) -> None:
        if self.done:
            return
        self.done = True
        if score and self.result == "?":
            try:
                self.result = score_game(self.moves, self.komi)
            except Exception as e:
                self.result, self.reason = "?", f"error: scoring {e}"
        try:
            self.opp.close()
        except Exception:
            pass

    def record(self, llm_name: str, settings: Dict) -> Dict:
        won = (self.result.startswith(self.llm_color)
               if self.result and self.result[0] in "BW" else None)
        return dict(game=self.idx, opponent=self.opponent_name, llm=llm_name,
                    llm_color=self.llm_color, komi=self.komi, result=self.result,
                    won=won, moves=len(self.moves), reason=self.reason,
                    seconds=round(time.time() - self.t0, 1),
                    llm_passes=sum(1 for c, m in self.moves
                                   if c == self.llm_color and m.lower() == "pass"),
                    engine_stats=dict(self.stats), settings=settings)


# --------------------------------------------------------------------------
def done_games(results_path: Optional[str]) -> set:
    if not results_path or not os.path.exists(results_path):
        return set()
    done = set()
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # A game that was in flight when the endpoint died is written out
            # with reason "interrupted", no result and no genmoves. It is not a
            # game, so it must not count as played: counting it here made a
            # resume skip it forever, and `summarise` scored it as a loss
            # (won=False). A vLLM engine stall took out 48 such rows across
            # three v6c2 ladders before this was fixed.
            if rec.get("reason") == "interrupted":
                continue
            done.add(rec["game"])
    return done


def run_ladder(complete_batch: Callable, opponent: str = "random", games: int = 20,
               komi: float = DEFAULT_KOMI, alternate: bool = True,
               results_path: Optional[str] = None, sgf_dir: Optional[str] = None,
               llm_name: str = "llm", system_prompt: str = SYSTEM_PLAY_V5,
               valid_list: str = "legal", eye_guard: str = "atari",
               n_samples: int = 1, max_moves: int = MAX_MOVES,
               batch_games: int = BATCH_GAMES, progress=print) -> Dict:
    """`complete_batch(list_of_message_lists) -> list_of_lists_of_completions`."""
    already = done_games(results_path)
    if already:
        progress(f"[ladder] resuming: {len(already)} of {games} games already played")
    todo = [i for i in range(games) if i not in already]
    settings = dict(n_samples=n_samples, eye_guard=eye_guard, valid_list=valid_list,
                    komi=komi, alternate=alternate, max_moves=max_moves)

    for start in range(0, len(todo), batch_games):
        chunk = todo[start:start + batch_games]
        live = [Game(i, opponent, (i % 2 == 0) if alternate else True, komi,
                     system_prompt, valid_list, eye_guard, max_moves) for i in chunk]
        recorded = set()

        def flush():
            """Write every game that has finished since the last call. Per game,
            not per chunk: a 50-game run then shows progress as it goes, and a
            SIGTERM (jobctl pause) costs one game instead of fifty."""
            for g in live:
                if not g.done or g.idx in recorded:
                    continue
                recorded.add(g.idx)
                rec = g.record(llm_name, settings)
                if results_path:
                    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
                    with open(results_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                if sgf_dir:
                    os.makedirs(sgf_dir, exist_ok=True)
                    pb, pw = ((llm_name, opponent) if g.llm_is_black else (opponent, llm_name))
                    with open(os.path.join(sgf_dir, f"g{g.idx:04d}_{pb}_vs_{pw}.sgf"), "w") as f:
                        f.write(sgf_of(g.moves, komi, pb, pw, g.result))
                progress(f"[ladder] game {g.idx}: {rec['result']} ({rec['reason']}, "
                         f"{rec['moves']} moves, {rec['seconds']}s) won={rec['won']}")

        try:
            while any(not g.done for g in live):
                for g in live:                       # opponent moves are cheap
                    while not g.done and not g.llm_turn:
                        g.play_opponent()
                flush()
                waiting = [g for g in live if not g.done and g.llm_turn]
                if not waiting:
                    continue
                outs = complete_batch([g.messages() for g in waiting])
                for g, completions in zip(waiting, outs):
                    g.play_llm(completions if isinstance(completions, list) else [completions])
                flush()
        finally:
            # An exception (SIGTERM from `jobctl pause`, a dead server) leaves
            # games half-played: record them as undecided rather than scoring a
            # partial board and counting it as a win or a loss.
            for g in live:
                if not g.done:
                    g.result, g.reason = "?", g.reason or "interrupted"
                    g.finish(score=False)
            flush()
    return summarise(results_path, games) if results_path else {}


def summarise(results_path: str, expected: Optional[int] = None) -> Dict:
    recs = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # See done_games(): an interrupted row is a casualty of a dead
            # endpoint, not a played game. Dropping it here also means a
            # resumed run's replacement row is the only one that counts.
            if rec.get("reason") == "interrupted":
                continue
            recs.append(rec)
    decided = [r for r in recs if r["won"] is not None]
    wins = sum(1 for r in decided if r["won"])
    # komi 7 is an integer, so a 9x9 game can end exactly level. GnuGo prints
    # "0" for a jigo; it is a result, not a failure, and counts as half a win.
    draws = sum(1 for r in recs if r["won"] is None and r["result"].strip() == "0")
    scored = len(decided) + draws
    n = max(1, len(recs))
    out = dict(games=len(recs), decided=len(decided), draws=draws, wins=wins,
               win_rate=round((wins + 0.5 * draws) / scored, 4) if scored else None,
               opponent=recs[0]["opponent"] if recs else None,
               llm=recs[0]["llm"] if recs else None,
               mean_moves=round(sum(r["moves"] for r in recs) / n, 1),
               forced_passes=sum(r["engine_stats"].get("forced_passes", 0) for r in recs),
               illegal=sum(r["engine_stats"].get("illegal", 0) for r in recs),
               no_move=sum(r["engine_stats"].get("no_move", 0) for r in recs),
               eye_guard_hits=sum(r["engine_stats"].get("eye_guard_hits", 0) for r in recs),
               errors=sum(1 for r in recs if r["reason"].startswith("error")))
    if expected:
        out["expected"] = expected
    return out


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------
def make_endpoint_complete(base_url: str, model: str, api_key: str = "EMPTY",
                           temperature: float = 0.6, top_p: float = 0.95,
                           max_tokens: int = 512, n: int = 1,
                           concurrency: int = 16, timeout: float = 900.0) -> Callable:
    from concurrent.futures import ThreadPoolExecutor
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def one(messages):
        body = dict(model=model, messages=messages, temperature=temperature, top_p=top_p,
                    max_tokens=max_tokens, n=n,
                    chat_template_kwargs={"enable_thinking": False})
        last = None
        for _ in range(3):
            try:
                r = requests.post(url, json=body, headers=headers, timeout=timeout)
                r.raise_for_status()
                return [c["message"].get("content") or
                        c["message"].get("reasoning_content") or ""
                        for c in r.json()["choices"]]
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
        # Deliberately fatal. Returning "" here would make the engine pass, so a
        # stalled or dead server would quietly become a game full of forced
        # passes and a win rate that looks like a measurement.
        raise RuntimeError(f"LLM endpoint failed three times: {last!r}")

    def complete_batch(all_messages):
        with ThreadPoolExecutor(min(concurrency, max(1, len(all_messages)))) as ex:
            return list(ex.map(one, all_messages))

    return complete_batch


def make_hf_complete(model, tokenizer, n_samples: int = 1, temperature: float = 0.6,
                     max_tokens: int = 512) -> Callable:
    """One batched generation per ply, across all games waiting for a move."""
    import torch

    def complete_batch(all_messages):
        texts = [tokenizer.apply_chat_template(m, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False)
                 for m in all_messages]
        enc = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left",
                        add_special_tokens=False).to(model.device)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_tokens,
                                 do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None,
                                 top_p=0.95 if temperature > 0 else None,
                                 num_return_sequences=n_samples,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        if was_training:
            model.train()
        start = enc["input_ids"].shape[1]
        out = []
        for i in range(len(all_messages)):
            rows = gen[i * n_samples:(i + 1) * n_samples]
            out.append([tokenizer.decode(r[start:], skip_special_tokens=True) for r in rows])
        return out

    return complete_batch


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="served model name (or a label with --local)")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL",
                                                         "http://127.0.0.1:8100/v1"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--local", default=None,
                    help="LoRA adapter path, or 'base': run in this process")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompt-style", choices=["v5", "v6"], default="v5")
    ap.add_argument("--opponent", default="random", help="random | gnugo1 | gnugo10")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    ap.add_argument("--no-alternate", action="store_true")
    ap.add_argument("--n-samples", type=int, default=1,
                    help="completions per move; the first legal one is played. 1 (default) "
                         "measures the policy itself, >1 measures 'resample until legal'")
    ap.add_argument("--eye-guard", choices=["off", "atari", "all"], default="atari")
    ap.add_argument("--valid-list", choices=["legal", "empty"], default="legal")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch-games", type=int, default=BATCH_GAMES,
                    help="games in flight. They advance in lockstep, so one "
                         "server failure costs the whole batch — keep it well "
                         "below --games")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="per-request timeout; a stalled vLLM engine has been "
                         "seen to pause for minutes under GPU contention")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--results", default=None, help="JSONL results (append, resumable)")
    ap.add_argument("--sgf-dir", default=None)
    ap.add_argument("--out", default=None, help="summary JSON")
    args = ap.parse_args(argv)

    tag = os.path.basename((args.local or args.model).rstrip("/")) or args.model
    results = args.results or f"docs/eval/ladder_{tag}_{args.opponent}.jsonl"
    if args.prompt_style == "v6":
        from play_v6 import SYSTEM_PROMPT_V6 as sysmsg
    else:
        sysmsg = SYSTEM_PLAY_V5

    if args.local:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16,
                                                     device_map="cuda", trust_remote_code=True)
        if args.local != "base" and os.path.isdir(args.local):
            model = PeftModel.from_pretrained(model, args.local)
        complete = make_hf_complete(model, tokenizer, args.n_samples, args.temperature,
                                    args.max_tokens)
    else:
        complete = make_endpoint_complete(args.base_url, args.model, args.api_key,
                                          args.temperature, 0.95, args.max_tokens,
                                          args.n_samples, args.concurrency, args.timeout)

    summ = run_ladder(complete, opponent=args.opponent, games=args.games, komi=args.komi,
                      alternate=not args.no_alternate, results_path=results,
                      sgf_dir=args.sgf_dir, llm_name=tag, system_prompt=sysmsg,
                      valid_list=args.valid_list, eye_guard=args.eye_guard,
                      n_samples=args.n_samples, batch_games=args.batch_games)
    out_path = args.out or results.replace(".jsonl", ".json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
