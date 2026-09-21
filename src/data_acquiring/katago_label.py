"""Label positions with KataGo — the v6 generation's data engine (ADR 0007).

Input: JSONL, one position per row, as a move list

    {"id": "selfplay-000123-m17", "moves": [["B","D4"], ["W","F5"], ...],
     "source": "selfplay", ...anything else, carried through...}

Output: the same row plus the v5 eval schema, so every existing reward and
metric keeps working —

    katago_evals   {"D4": {"policy": 0.31, "winrate": 0.52, "scoreLead": 1.8,
                           "pv": ["D4","F5",...]},           # pv: top 3 only
                    ...,                                      # occupied: policy -1
                    "PASS": {"policy": ..., ...}}
    root_winrate, root_scoreLead, pass_policy, ownership (81 floats, row 9..1)

Runs the analysis engine inside the training container (the binary is CUDA-
linked and will not start on the bare host — CLAUDE.md, "Environment"):

    docker exec -it exp05 bash -lc \
      "cd /workspace && python src/data_acquiring/katago_label.py \
         --input data/positions_v6_raw.jsonl --out-dir data/labels_v6"

or, pausable, through the control plane:

    bash src/model_training/jobctl.sh start label \
        --input data/positions_v6_raw.jsonl --out-dir data/labels_v6

Chunked and idempotent: 2,000 positions per output file, written to `.tmp` and
renamed on completion, so `jobctl pause` (SIGTERM) costs at most one chunk and
`jobctl resume` re-runs the same command, skipping every finished chunk.

Measured on this GPU: ~20 positions/s at 50 visits (docs/EXP06-EVIDENCE.md §6);
labels use 100 visits by default.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

COLS = "ABCDEFGHJ"
KATAGO_EXE = "KataGo_engine/katago"
CONFIG_FILE = "src/data_acquiring/get_topk_from_katago/analysis.cfg"
MODEL_FILE = "KataGo_engine/KataGo18b9x9.gz"
CHUNK_SIZE = 2000
PV_TOP_K = 3


def policy_to_coords(policy: List[float]) -> Dict[str, float]:
    """KataGo's 1-D policy (row 9 first) -> {coordinate: probability}, plus PASS."""
    out = {}
    for i in range(81):
        x, y = i % 9, 8 - (i // 9)
        out[f"{COLS[x]}{y + 1}"] = policy[i]
    out["PASS"] = policy[81]
    return out


def next_player(moves) -> str:
    return "W" if (moves and moves[-1][0].upper().startswith("B")) else "B"


def build_query(row: dict, idx: int, visits: int, komi: float, rules: str) -> dict:
    moves = [[c.upper()[0], m.upper()] for c, m in row["moves"]]
    return dict(id=str(idx), moves=moves, rules=rules, komi=komi,
                boardXSize=9, boardYSize=9, maxVisits=visits,
                initialPlayer=row.get("to_move", next_player(moves)).upper()[0],
                includePolicy=True, includeOwnership=True)


def parse_response(row: dict, resp: dict) -> dict:
    evals: Dict[str, Dict] = {}
    if "policy" in resp:
        for coord, p in policy_to_coords(resp["policy"]).items():
            evals[coord] = {"policy": p, "winrate": None, "scoreLead": None}
    for rank, info in enumerate(resp.get("moveInfos", [])):
        mv = info.get("move", "").upper()
        if mv not in evals:
            continue
        evals[mv]["winrate"] = info.get("winrate")
        evals[mv]["scoreLead"] = info.get("scoreLead")
        evals[mv]["visits"] = info.get("visits")
        if rank < PV_TOP_K:
            evals[mv]["pv"] = [m.upper() for m in info.get("pv", [])]
    out = dict(row)
    out["katago_evals"] = evals
    root = resp.get("rootInfo", {})
    out["root_winrate"] = root.get("winrate")
    out["root_scoreLead"] = root.get("scoreLead")
    out["pass_policy"] = evals.get("PASS", {}).get("policy")
    if "ownership" in resp:
        out["ownership"] = [round(v, 4) for v in resp["ownership"]]
    return out


# --------------------------------------------------------------------------
class KataGo:
    """The analysis engine as a pipelined request/response stream."""

    def __init__(self, visits: int, threads: Optional[int] = None,
                 exe: str = KATAGO_EXE, config: str = CONFIG_FILE,
                 model: str = MODEL_FILE) -> None:
        for path in (exe, config, model):
            if not os.path.exists(path):
                raise SystemExit(f"missing {path} — run from the repo root inside the "
                                 f"container (the binary needs CUDA 12 + cuDNN 9)")
        cmd = [exe, "analysis", "-config", config, "-model", model,
               "-override-config", f"maxVisits={visits}"]
        if threads:
            cmd += ["-override-config", f"numAnalysisThreads={threads}"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1)
        self.stderr_tail: List[str] = []
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    def _drain_stderr(self) -> None:
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())
            del self.stderr_tail[:-40]

    def analyse(self, queries: List[dict]) -> Dict[str, dict]:
        """Send every query, then collect every answer. Returns {id: response}."""
        def write():
            for q in queries:
                self.proc.stdin.write(json.dumps(q) + "\n")
            self.proc.stdin.flush()

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        out: Dict[str, dict] = {}
        while len(out) < len(queries):
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("KataGo died:\n  " + "\n  ".join(self.stderr_tail[-10:]))
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue
            if resp.get("isDuringSearch") or "warning" in resp:
                continue
            if "error" in resp:
                print(f"[label] KataGo error: {resp['error']}", file=sys.stderr)
                out[resp.get("id", f"err{len(out)}")] = {}
                continue
            out[resp["id"]] = resp
        writer.join(timeout=5)
        return out

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


# --------------------------------------------------------------------------
def read_rows(path: str, limit: Optional[int] = None) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def chunk_path(out_dir: str, i: int) -> str:
    return os.path.join(out_dir, f"chunk_{i:05d}.jsonl")


_CHUNK_COUNTS: Dict[str, int] = {}


def chunk_done(path: str, expected: int) -> bool:
    """A chunk counts as finished when its file exists and is non-empty.

    The row count can legitimately be lower than the input count (KataGo can
    refuse a position), so the check is "exists and plausible", not equality —
    a stricter test would re-run a chunk forever. Chunks are written to `.tmp`
    and renamed, so a half-written file is never seen here.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, encoding="utf-8") as f:
        n = sum(1 for line in f if line.strip())
    return 0 < n <= expected


def already_labelled(row: dict) -> bool:
    return isinstance(row.get("katago_evals"), dict) and bool(row["katago_evals"])


def label_file(input_path: str, out_dir: str, visits: int = 100, komi: float = 7.0,
               rules: str = "chinese", chunk_size: int = CHUNK_SIZE,
               limit: Optional[int] = None, threads: Optional[int] = None,
               skip_labelled: bool = True, log=print) -> Dict:
    rows = read_rows(input_path, limit)
    os.makedirs(out_dir, exist_ok=True)
    n_chunks = (len(rows) + chunk_size - 1) // chunk_size
    log(f"[label] {len(rows)} positions -> {n_chunks} chunks of {chunk_size} "
        f"({visits} visits) in {out_dir}")

    todo = [i for i in range(n_chunks)
            if not chunk_done(chunk_path(out_dir, i),
                              len(rows[i * chunk_size:(i + 1) * chunk_size]))]
    if len(todo) < n_chunks:
        log(f"[label] resuming: {n_chunks - len(todo)} chunks already done")
    if not todo:
        return dict(positions=len(rows), chunks=n_chunks, labelled=0, seconds=0.0)

    engine = KataGo(visits, threads)
    t0 = time.time()
    labelled = passed_through = skipped = 0
    try:
        for ci in todo:
            part = rows[ci * chunk_size:(ci + 1) * chunk_size]
            t1 = time.time()
            # Rows that already carry labels (the human corpus, analysed at 500
            # visits in the v3 pipeline — its source SGFs are gone, so it cannot
            # be replayed) are written through untouched.
            work = [(i, r) for i, r in enumerate(part)
                    if not (skip_labelled and already_labelled(r))]
            work = [(i, r) for i, r in work if r.get("moves") is not None]
            queries = [build_query(r, i, visits, komi, rules) for i, r in work]
            responses = engine.analyse(queries) if queries else {}
            tmp = chunk_path(out_dir, ci) + ".tmp"
            n_written = 0
            with open(tmp, "w", encoding="utf-8") as f:
                for i, r in enumerate(part):
                    if skip_labelled and already_labelled(r):
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        passed_through += 1
                        n_written += 1
                        continue
                    resp = responses.get(str(i))
                    if not resp:
                        skipped += 1
                        continue
                    out = parse_response(r, resp)
                    out["label_visits"] = visits
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                    labelled += 1
                    n_written += 1
            os.replace(tmp, chunk_path(out_dir, ci))
            _CHUNK_COUNTS[chunk_path(out_dir, ci)] = n_written
            dt = time.time() - t1
            log(f"[label] chunk {ci + 1}/{n_chunks}: {len(queries)} analysed in {dt:.1f}s "
                f"({len(queries) / max(dt, 1e-9):.1f} pos/s), "
                f"{n_written} rows written")
    finally:
        engine.close()
    total = time.time() - t0
    return dict(positions=len(rows), chunks=n_chunks, labelled=labelled,
                passed_through=passed_through, dropped=skipped,
                seconds=round(total, 1),
                rate=round(labelled / max(total, 1e-9), 2))


def merge_chunks(out_dir: str, dest: str) -> int:
    n = 0
    with open(dest, "w", encoding="utf-8") as out:
        for name in sorted(os.listdir(out_dir)):
            if not (name.startswith("chunk_") and name.endswith(".jsonl")):
                continue
            with open(os.path.join(out_dir, name), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        out.write(line)
                        n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="JSONL of move lists")
    ap.add_argument("--out-dir", required=True, help="chunk directory (resumable)")
    ap.add_argument("--visits", type=int, default=100)
    ap.add_argument("--komi", type=float, default=7.0)
    ap.add_argument("--rules", default="chinese")
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--threads", type=int, default=None,
                    help="numAnalysisThreads override (default: analysis.cfg)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--merge-to", default=None, help="also concatenate the chunks here")
    ap.add_argument("--relabel-labelled", action="store_true",
                    help="re-analyse rows that already carry katago_evals "
                         "(default: write them through untouched)")
    args = ap.parse_args(argv)

    stats = label_file(args.input, args.out_dir, args.visits, args.komi, args.rules,
                       args.chunk_size, args.limit, args.threads,
                       skip_labelled=not args.relabel_labelled)
    if args.merge_to:
        stats["merged"] = merge_chunks(args.out_dir, args.merge_to)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
