"""Rule probe — can the model read a 9x9 board at all?

Six tasks (`rule_tasks.PROBE_TASKS`), 200 questions each by default, drawn with
a fixed seed from the held-out positions in `data/eval_positions_v5.jsonl`, all
graded against the rules engine on the CPU. This is the measurement behind
ADR 0007: base, v4 and v5c are at chance on liberties (~10%), capture (0%) and
legality (~50%), which is why v6 teaches perception by SFT before GRPO.

Two backends:

  * an OpenAI-compatible endpoint (`--base-url`, i.e. `serve_llm.sh`), for
    measuring a served checkpoint;
  * an in-process transformers model, for use as a training callback
    (`probe_model(model, tokenizer, ...)`).

    python src/eval/rule_probe.py --model go-v5c --base-url http://127.0.0.1:8100/v1
    python src/eval/rule_probe.py --model runs/Qwen3-8B-SFT-Go-v6a --local

Exit gates (ADR 0007 Stage 1): next_state >= 0.99, liberties >= 0.95,
atari_list >= 0.90, legal_moves F1 >= 0.98.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

from board_utils import board_from_prompt  # noqa: E402
from rule_tasks import (  # noqa: E402
    PROBE_TASKS, Task, build_task, grade_task, messages_for,
)

# The v5 held-out file is NOT a valid probe set for a v6 model: the 502
# positions it holds are identity records of the human corpus, the whole of
# which went into the v6 position pool, so 398 rules-SFT training examples were
# built from those very boards. Probe a v6 checkpoint on
# `data/eval_positions_v6.jsonl` (232 games held out of the entire v6
# pipeline); the v5 file stays the default only so base/v4/v5c numbers remain
# comparable with docs/EXP06-EVIDENCE.md §3.
DEFAULT_POSITIONS = "data/eval_positions_v5.jsonl"
HELDOUT_V6 = "data/eval_positions_v6.jsonl"
GATES = {
    "next_state": ("acc", 0.99),
    "liberties": ("acc", 0.95),
    "atari_list": ("acc", 0.90),
    "legal_moves": ("f1_mean", 0.98),
}


# --------------------------------------------------------------------------
# question set
# --------------------------------------------------------------------------
def load_positions(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_questions(n_per_task: int, tasks: List[str], positions_path: str,
                    seed: int = 7) -> List[Task]:
    """Deterministic: same seed and same file give the same questions, so two
    checkpoints are always compared on identical work."""
    rows = load_positions(positions_path)
    rng = random.Random(seed)
    rng.shuffle(rows)
    out: List[Task] = []
    per_task: Dict[str, int] = {t: 0 for t in tasks}
    for row in rows:
        if all(per_task[t] >= n_per_task for t in tasks):
            break
        try:
            board, color = board_from_prompt(row["user_prompt"])
        except ValueError:
            continue
        for t in tasks:
            if per_task[t] >= n_per_task:
                continue
            task = build_task(t, board, color, rng)
            if task is None:
                continue
            task.meta["original_id"] = row.get("original_id")
            out.append(task)
            per_task[t] += 1
    return out


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------
def make_endpoint_answer_fn(base_url: str, model: str, api_key: str = "EMPTY",
                            max_tokens: int = 512, temperature: float = 0.0,
                            concurrency: int = 16, timeout: float = 600.0) -> Callable:
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def ask(messages):
        body = dict(model=model, messages=messages, temperature=temperature,
                    top_p=1.0, max_tokens=max_tokens,
                    chat_template_kwargs={"enable_thinking": False})
        err = "unknown"
        for _ in range(3):
            try:
                r = requests.post(url, json=body, headers=headers, timeout=timeout)
                r.raise_for_status()
                j = r.json()
                choice = j["choices"][0]
                txt = choice["message"].get("content") or ""
                if not txt and choice["message"].get("reasoning_content"):
                    txt = choice["message"]["reasoning_content"]
                return txt, choice.get("finish_reason"), j.get("usage", {}).get("completion_tokens")
            except Exception as e:  # noqa: BLE001 — network/server flakiness
                err = repr(e)
                time.sleep(2)
        return f"ERROR {err}", "error", None

    def answer_fn(all_messages):
        with ThreadPoolExecutor(concurrency) as ex:
            return list(ex.map(ask, all_messages))

    return answer_fn


def make_hf_answer_fn(model, tokenizer, batch_size: int = 16,
                      max_new_tokens: int = 512) -> Callable:
    """In-process greedy generation, for the training callbacks."""
    import torch

    def answer_fn(all_messages):
        out = []
        was_training = model.training
        model.eval()
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        for i in range(0, len(all_messages), batch_size):
            chunk = all_messages[i:i + batch_size]
            texts = [tokenizer.apply_chat_template(m, tokenize=False,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False)
                     for m in chunk]
            enc = tokenizer(texts, return_tensors="pt", padding=True,
                            padding_side="left", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                                     do_sample=False, pad_token_id=pad_id)
            for j in range(len(chunk)):
                new = gen[j][enc["input_ids"].shape[1]:]
                n_tok = int((new != pad_id).sum())
                txt = tokenizer.decode(new, skip_special_tokens=True)
                out.append((txt, "length" if n_tok >= max_new_tokens else "stop", n_tok))
        if was_training:
            model.train()
        return out

    return answer_fn


# --------------------------------------------------------------------------
# run + summarise
# --------------------------------------------------------------------------
def run_probe(questions: List[Task], answer_fn: Callable,
              records_path: Optional[str] = None) -> Dict:
    t0 = time.time()
    outs = answer_fn([messages_for(q) for q in questions])
    records = []
    for q, (txt, finish, ntok) in zip(questions, outs):
        result = grade_task(q, txt)
        records.append(dict(task=q.name, meta=q.meta, gold=str(q.answer)[:200],
                            finish=finish, ntok=ntok, text=txt[-1200:], **result))
    if records_path:
        os.makedirs(os.path.dirname(records_path) or ".", exist_ok=True)
        with open(records_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return summarise(records, elapsed=round(time.time() - t0, 1))


def summarise(records: List[Dict], elapsed: Optional[float] = None) -> Dict:
    summ: Dict = {}
    tasks = sorted({r["task"] for r in records})
    for t in tasks:
        rs = [r for r in records if r["task"] == t]
        n = len(rs)
        d = dict(n=n,
                 acc=round(sum(bool(r["ok"]) for r in rs) / max(1, n), 4),
                 truncated=sum(r["finish"] == "length" for r in rs),
                 errors=sum(r["finish"] == "error" for r in rs),
                 mean_tok=round(sum((r["ntok"] or 0) for r in rs) / max(1, n), 1))
        if any("f1" in r for r in rs):
            d["f1_mean"] = round(sum(r.get("f1", 0.0) for r in rs) / max(1, n), 4)
        if t == "next_state":
            d["board_acc"] = round(sum(r.get("board_ok", False) for r in rs) / max(1, n), 4)
            d["captured_acc"] = round(sum(r.get("captured_ok", False) for r in rs) / max(1, n), 4)
        if t == "atari_list":
            d["recall_mean"] = round(sum(r.get("recall", 0.0) for r in rs) / max(1, n), 4)
            for key, sel in (("acc_when_none", lambda r: r["meta"].get("n") == 0),
                             ("acc_when_some", lambda r: r["meta"].get("n", 0) > 0)):
                x = [r for r in rs if sel(r)]
                d[key] = round(sum(bool(r["ok"]) for r in x) / len(x), 4) if x else None
        if t == "legality":
            for kind in ("legal", "occupied", "illegal_empty"):
                x = [r for r in rs if r["meta"].get("kind") == kind]
                d[f"acc_{kind}"] = round(sum(bool(r["ok"]) for r in x) / len(x), 4) if x else None
        summ[t] = d
    summ["_gates"] = gate_report(summ)
    summ["_mean_acc"] = round(
        sum(summ[t]["acc"] for t in tasks) / max(1, len(tasks)), 4)
    if elapsed is not None:
        summ["_elapsed_s"] = elapsed
    return summ


def gate_report(summ: Dict) -> Dict:
    out = {}
    for task, (metric, threshold) in GATES.items():
        got = summ.get(task, {}).get(metric)
        out[f"{task}.{metric}"] = dict(value=got, threshold=threshold,
                                       passed=(got is not None and got >= threshold))
    out["all_passed"] = all(v["passed"] for k, v in out.items() if k != "all_passed")
    return out


def probe_model(model, tokenizer, n_per_task: int = 50, tasks: Optional[List[str]] = None,
                positions_path: str = DEFAULT_POSITIONS, seed: int = 7,
                batch_size: int = 16, records_path: Optional[str] = None) -> Dict:
    """Entry point for the training callbacks (in-process model)."""
    tasks = tasks or PROBE_TASKS
    questions = build_questions(n_per_task, tasks, positions_path, seed)
    return run_probe(questions, make_hf_answer_fn(model, tokenizer, batch_size),
                     records_path)


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="served model name, or a local path with --local")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL",
                                                         "http://127.0.0.1:8100/v1"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--local", action="store_true",
                    help="load the model in this process instead of calling a server")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B",
                    help="with --local: the base the adapter in --model sits on")
    ap.add_argument("--n", type=int, default=200, help="questions per task")
    ap.add_argument("--tasks", default=",".join(PROBE_TASKS))
    ap.add_argument("--positions", default=DEFAULT_POSITIONS)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default=None, help="summary JSON (default: docs/eval/…)")
    ap.add_argument("--records", default=None, help="per-question JSONL")
    ap.add_argument("--tag", default=None, help="name used in the output files")
    args = ap.parse_args(argv)

    tasks = [t for t in args.tasks.split(",") if t]
    questions = build_questions(args.n, tasks, args.positions, args.seed)
    counts = {t: sum(1 for q in questions if q.name == t) for t in tasks}
    print(f"[probe] {len(questions)} questions: {counts}", file=sys.stderr)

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
                                            args.max_tokens, 0.0, args.concurrency)

    out_path = args.out or f"docs/eval/rule_probe_{tag}.json"
    records = args.records or f"docs/eval/rule_probe_{tag}.jsonl"
    summ = run_probe(questions, answer_fn, records)
    summ["_model"] = tag
    summ["_n_per_task"] = args.n
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))
    print(f"[probe] wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
