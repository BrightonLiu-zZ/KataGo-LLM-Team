"""The v6 evaluation tools as transformers callbacks.

The gates in ADR 0007 are about behaviour, not loss: rule-probe accuracy after
Stage 1, KataGo top-k and a win rate against the random bot after Stage 2. A
run that only logs its loss cannot tell you whether it is passing them — exp05c
logged a healthy reward for six thousand steps while playing at random. So the
probe, the top-k eval and (optionally) a short ladder run inside the training
process, on the live weights, and land on the same W&B run as the loss.

Everything is generated in-process with `model.generate`, so no server and no
adapter export is needed. Generation is memory-hungry next to a training step;
each tool is wrapped so that an OOM is logged and skipped rather than killing a
multi-day run.

    callbacks = build_sft_callbacks(stage="rules", output_dir=OUTPUT_DIR)
    callbacks = build_grpo_callbacks(output_dir=OUTPUT_DIR, every_steps=500)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

from transformers import TrainerCallback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src", "rank_eval"))

import ladder as ladder_mod  # noqa: E402
import rule_probe  # noqa: E402
import topk_eval  # noqa: E402


_WANDB_AXIS_READY = False


def _wandb_log(metrics: Dict, step: int) -> None:
    """Log the suite's metrics against an x-axis of its own.

    Deliberately not `wandb.log(..., step=step)`. wandb keeps one global step
    counter, and TRL's own logging advances it far past the trainer's step: at
    exp06c step 500 wandb refused the whole eval point with "Tried to log to
    step 500 that is less than the current step 16549 ... this data will be
    ignored", so every eval silently never reached the dashboard. Declaring
    `eval/step` as the step metric puts these panels on the trainer's step no
    matter where the global counter has got to.
    """
    global _WANDB_AXIS_READY
    try:
        import wandb
        if wandb.run is None:
            return
        if not _WANDB_AXIS_READY:
            wandb.define_metric("eval/step")
            for pattern in ("eval_probe/*", "eval_topk/*", "eval_ladder_*"):
                wandb.define_metric(pattern, step_metric="eval/step")
            _WANDB_AXIS_READY = True
        wandb.log({**metrics, "eval/step": step})
    except Exception:
        pass


def _flatten(prefix: str, d: Dict) -> Dict:
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out.update(_flatten(f"{prefix}{k}/", v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
        elif isinstance(v, bool):
            out[f"{prefix}{k}"] = int(v)
    return out


class EvalSuiteCallback(TrainerCallback):
    """Runs the probe / top-k / ladder tools on the live model."""

    def __init__(self, output_dir: str, tools: Sequence[str] = ("probe",),
                 every_steps: Optional[int] = None, on_epoch: bool = True,
                 on_train_end: bool = True,
                 probe_n: int = 50, probe_tasks: Optional[List[str]] = None,
                 topk_limit: int = 100, prompt_style: str = "v5",
                 ladder_games: int = 0, ladder_opponents: Sequence[str] = ("random",),
                 batch_size: int = 8, max_new_tokens: int = 512,
                 positions_path: str = rule_probe.DEFAULT_POSITIONS,
                 log=print) -> None:
        self.output_dir = output_dir
        self.tools = tuple(tools)
        self.every_steps = every_steps
        self.on_epoch = on_epoch
        self.on_train_end_flag = on_train_end
        self.probe_n = probe_n
        self.probe_tasks = probe_tasks
        self.topk_limit = topk_limit
        self.prompt_style = prompt_style
        self.ladder_games = ladder_games
        self.ladder_opponents = tuple(ladder_opponents)
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.positions_path = positions_path
        self.log = log
        self.last_step = -1
        self.history: List[Dict] = []

    # ---- hooks ----
    def on_step_end(self, args, state, control, **kwargs):
        if self.every_steps and state.global_step % self.every_steps == 0:
            self._run(state, kwargs, why=f"step-{state.global_step}")
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.on_epoch:
            self._run(state, kwargs, why=f"epoch-{state.epoch:.2f}")
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.on_train_end_flag:
            self._run(state, kwargs, why="train-end")
        return control

    # ---- the work ----
    def _tokenizer(self, kwargs):
        return kwargs.get("processing_class") or kwargs.get("tokenizer")

    def _run(self, state, kwargs, why: str) -> Optional[Dict]:
        if state.global_step == self.last_step:
            return None
        self.last_step = state.global_step
        model, tokenizer = kwargs.get("model"), self._tokenizer(kwargs)
        if model is None or tokenizer is None:
            self.log(f"[eval] {why}: no model/tokenizer in callback kwargs — skipped")
            return None
        t0 = time.time()
        report: Dict = {"step": state.global_step, "why": why}
        for tool in self.tools:
            try:
                if tool == "probe":
                    report["probe"] = rule_probe.probe_model(
                        model, tokenizer, n_per_task=self.probe_n,
                        tasks=self.probe_tasks, positions_path=self.positions_path,
                        batch_size=self.batch_size)
                elif tool == "topk":
                    report["topk"] = topk_eval.eval_model(
                        model, tokenizer, positions_path=self.positions_path,
                        limit=self.topk_limit, style=self.prompt_style,
                        batch_size=self.batch_size, max_new_tokens=self.max_new_tokens)
                elif tool == "ladder" and self.ladder_games:
                    complete = ladder_mod.make_hf_complete(
                        model, tokenizer, n_samples=1, temperature=0.6,
                        max_tokens=self.max_new_tokens)
                    sysmsg = _system_prompt(self.prompt_style)
                    for opp in self.ladder_opponents:
                        path = os.path.join(self.output_dir, "eval",
                                            f"ladder_step{state.global_step}_{opp}.jsonl")
                        report[f"ladder_{opp}"] = ladder_mod.run_ladder(
                            complete, opponent=opp, games=self.ladder_games,
                            results_path=path, llm_name=f"step{state.global_step}",
                            system_prompt=sysmsg, batch_games=min(8, self.ladder_games),
                            progress=lambda s: None)
            except Exception as e:  # OOM, dead subprocess, malformed data
                self.log(f"[eval] {why}: {tool} failed: {type(e).__name__}: {e}")
                report[tool] = {"error": f"{type(e).__name__}: {e}"}
                _empty_cache()
        report["seconds"] = round(time.time() - t0, 1)
        self._emit(report, state.global_step)
        return report

    def _emit(self, report: Dict, step: int) -> None:
        self.history.append(report)
        metrics = {}
        for tool in ("probe", "topk"):
            if isinstance(report.get(tool), dict):
                metrics.update(_flatten(f"eval_{tool}/", report[tool]))
        for key, val in report.items():
            if key.startswith("ladder_") and isinstance(val, dict) and val.get("win_rate") is not None:
                metrics[f"eval_{key}/win_rate"] = val["win_rate"]
        _wandb_log(metrics, step)
        try:
            os.makedirs(os.path.join(self.output_dir, "eval"), exist_ok=True)
            with open(os.path.join(self.output_dir, "eval", "suite.jsonl"), "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(report, default=str) + "\n")
        except OSError:
            pass
        head = {k: v for k, v in metrics.items()
                if k.endswith(("/acc", "/f1_mean", "/top1", "/top3", "/legal", "/win_rate"))}
        self.log(f"[eval] step {step} ({report['seconds']}s): "
                 f"{json.dumps(head, sort_keys=True)}")


def _system_prompt(style: str) -> str:
    if style == "v6":
        from play_v6 import SYSTEM_PROMPT_V6
        return SYSTEM_PROMPT_V6
    from llm_gtp import SYSTEM_PROMPT
    return SYSTEM_PROMPT


def _empty_cache() -> None:
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------
# Cost of the in-process tools, measured on this GPU with an 8B model that
# does not stop early (~25 tokens/s per sequence, one batched generate per
# ply): a probe question or a top-k position is ~10 s / batch, and a ladder
# game is ~100 plies. So probe+top-k are minutes and a ladder is tens of
# minutes. The ladder therefore runs once per SFT epoch, and NOT inside the
# GRPO loop — for GRPO it is run offline against the served checkpoint
# (`src/eval/ladder.py --model ...`), which vLLM makes ~10x faster.
def build_sft_callbacks(stage: str, output_dir: str, **overrides) -> List[TrainerCallback]:
    """Stage 1 is graded by the rule probe; stage 2 by top-k, PASS behaviour and
    a short ladder against the random bot."""
    v6_positions = os.path.join(_REPO, "data", "eval_positions_v6.jsonl")
    heldout = ("data/eval_positions_v6.jsonl" if os.path.exists(v6_positions)
               else rule_probe.DEFAULT_POSITIONS)
    if stage == "rules":
        # NOT the v5 held-out file: its boards are human-corpus identity
        # records, and the whole human corpus went into the v6 position pool.
        cfg = dict(tools=("probe",), probe_n=50, on_epoch=True, prompt_style="v5",
                   batch_size=8, positions_path=heldout)
    else:
        # the v6 eval positions also carry `pass_is_top`, so the terminal-PASS
        # gate can be measured
        cfg = dict(tools=("probe", "topk", "ladder"), probe_n=25, topk_limit=100,
                   ladder_games=10, ladder_opponents=("random",), on_epoch=True,
                   prompt_style="v6", batch_size=8, positions_path=heldout)
    cfg.update(overrides)
    return [EvalSuiteCallback(output_dir, **cfg)]


def build_grpo_callbacks(output_dir: str, every_steps: int = 500,
                         **overrides) -> List[TrainerCallback]:
    cfg = dict(tools=("topk", "probe"), every_steps=every_steps, on_epoch=False,
               probe_n=25, topk_limit=400, ladder_games=0, prompt_style="v6",
               batch_size=4, max_new_tokens=384,
               positions_path="data/eval_positions_v6.jsonl")
    cfg.update(overrides)
    return [EvalSuiteCallback(output_dir, **cfg)]
