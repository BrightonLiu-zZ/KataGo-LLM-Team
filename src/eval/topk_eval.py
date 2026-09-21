"""Top-k agreement with KataGo on the held-out positions — the training-internal
metric of ADR 0007 (targets: top-1 >= 30%, top-3 >= 55% after Stage 3).

For every position in `data/eval_positions_v5.jsonl` the model is asked for one
move; the move is ranked against KataGo's policy over the evaluated points
(the same ranking `tmp/exp06_prototypes/reward_ruler/topk_refs.py` used, so the
reference rows in docs/EXP06-EVIDENCE.md §1 stay comparable). Reported:

  top1 / top3 / top10   share of positions where the move is in KataGo's top k
  legal                 share of moves that are legal for the side to move
  core_mean             the v5 core reward — for continuity only (ADR 0002:
                        never compare reward across generations)
  pass_rate             share of PASS answers
  terminal_pass_acc     on rows flagged `pass_is_top`, how often the model
                        passed (the Stage 2 gate wants >= 90%)

Prompt style: `--prompt-style v5` reproduces the v4/v5 training prompt (every
empty point in the valid list); `v6` uses the v6 play prompt (the *legal* list).
A v6 model must be measured with v6, older checkpoints with v5.

    python src/eval/topk_eval.py --model go-v5c --base-url http://127.0.0.1:8100/v1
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
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))
sys.path.insert(0, os.path.join(_REPO, "src", "model_training"))

from board_utils import board_from_prompt, legal_moves, letter_of  # noqa: E402
from llm_gtp import SYSTEM_PROMPT as SYSTEM_PLAY_V5  # noqa: E402
from reward_v5 import composite_core, extract_move  # noqa: E402
from rule_probe import make_endpoint_answer_fn, make_hf_answer_fn  # noqa: E402

DEFAULT_POSITIONS = "data/eval_positions_v5.jsonl"


def katago_rank(move: str, evals: dict) -> Optional[int]:
    """1-based rank of `move` in KataGo's policy order over evaluated points.
    Occupied points carry policy -1 and are excluded, as they were when the
    v5 reward ruler was measured."""
    ranked = sorted(((c.upper(), m.get("policy", -1)) for c, m in evals.items()
                     if isinstance(m, dict) and m.get("policy", -1) >= 0),
                    key=lambda kv: -kv[1])
    for i, (c, _) in enumerate(ranked):
        if c == move.upper():
            return i + 1
    return None


def build_prompt(row: dict, style: str) -> str:
    if style == "v5":
        return row["user_prompt"]
    board, color = board_from_prompt(row["user_prompt"])
    return board.build_user_prompt(letter_of(color), valid_list="legal")


def system_prompt(style: str) -> str:
    if style == "v5":
        return SYSTEM_PLAY_V5
    from play_v6 import SYSTEM_PROMPT_V6
    return SYSTEM_PROMPT_V6


def evaluate(rows: List[dict], answer_fn: Callable, style: str = "v5",
             records_path: Optional[str] = None) -> Dict:
    sysmsg = system_prompt(style)
    messages = [[{"role": "system", "content": sysmsg},
                 {"role": "user", "content": build_prompt(r, style)}] for r in rows]
    t0 = time.time()
    outs = answer_fn(messages)

    records = []
    for row, (txt, finish, ntok) in zip(rows, outs):
        board, color = board_from_prompt(row["user_prompt"])
        legal = set(legal_moves(board, color))
        move = extract_move(txt)
        rank = katago_rank(move, row.get("katago_evals", {})) if move else None
        is_legal = bool(move) and (move == "PASS" or move in legal)
        records.append(dict(
            original_id=row.get("original_id"), move=move, rank=rank, legal=is_legal,
            core=composite_core(move, row.get("katago_evals", {}), row.get("root_winrate"))
            if (move and is_legal) else 0.0,
            pass_is_top=row.get("pass_is_top"), finish=finish, ntok=ntok,
            text=txt[-800:]))
    if records_path:
        os.makedirs(os.path.dirname(records_path) or ".", exist_ok=True)
        with open(records_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return summarise(records, round(time.time() - t0, 1))


def summarise(records: List[Dict], elapsed: Optional[float] = None) -> Dict:
    n = max(1, len(records))
    def top(k):
        return round(sum(1 for r in records if r["rank"] and r["rank"] <= k) / n, 4)
    terminal = [r for r in records if r.get("pass_is_top")]
    out = dict(
        n=len(records),
        top1=top(1), top3=top(3), top10=top(10),
        legal=round(sum(1 for r in records if r["legal"]) / n, 4),
        no_move=sum(1 for r in records if not r["move"]),
        pass_rate=round(sum(1 for r in records if r["move"] == "PASS") / n, 4),
        core_mean=round(sum(r["core"] for r in records) / n, 4),
        mean_tok=round(sum((r["ntok"] or 0) for r in records) / n, 1),
        truncated=sum(1 for r in records if r["finish"] == "length"),
    )
    if terminal:
        out["terminal_n"] = len(terminal)
        out["terminal_pass_acc"] = round(
            sum(1 for r in terminal if r["move"] == "PASS") / len(terminal), 4)
    if elapsed is not None:
        out["_elapsed_s"] = elapsed
    return out


def eval_model(model, tokenizer, positions_path: str = DEFAULT_POSITIONS,
               limit: Optional[int] = None, style: str = "v5", batch_size: int = 16,
               max_new_tokens: int = 512, records_path: Optional[str] = None) -> Dict:
    """Entry point for the training callbacks (in-process model)."""
    rows = load_rows(positions_path, limit)
    return evaluate(rows, make_hf_answer_fn(model, tokenizer, batch_size, max_new_tokens),
                    style, records_path)


def load_rows(path: str, limit: Optional[int] = None) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL",
                                                         "http://127.0.0.1:8100/v1"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--positions", default=DEFAULT_POSITIONS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt-style", choices=["v5", "v6"], default="v5")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--records", default=None)
    args = ap.parse_args(argv)

    rows = load_rows(args.positions, args.limit)
    tag = args.tag or os.path.basename(args.model.rstrip("/"))
    if args.local:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16,
                                                     device_map="cuda", trust_remote_code=True)
        if os.path.isdir(args.model):
            model = PeftModel.from_pretrained(model, args.model)
        answer_fn = make_hf_answer_fn(model, tokenizer, max_new_tokens=args.max_tokens)
    else:
        answer_fn = make_endpoint_answer_fn(args.base_url, args.model, args.api_key,
                                            args.max_tokens, args.temperature,
                                            args.concurrency)
    out_path = args.out or f"docs/eval/topk_{tag}_{args.prompt_style}.json"
    records = args.records or f"docs/eval/topk_{tag}_{args.prompt_style}.jsonl"
    summ = evaluate(rows, answer_fn, args.prompt_style, records)
    summ["_model"] = tag
    summ["_prompt_style"] = args.prompt_style
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
