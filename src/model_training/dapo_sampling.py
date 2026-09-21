"""DAPO dynamic sampling for TRL's GRPOTrainer (ADR 0007 Stage 3).

A group whose generations all get the same reward has zero advantage and
contributes nothing to the gradient. exp05c spent ~23% of every batch on such
groups and the fraction never fell. DAPO's answer is to *replace* those prompts
rather than carry them: keep sampling until the batch is full of prompts that
actually discriminate.

TRL 1.9.2 has no such knob (`grep dynamic_sampling` on the trainer comes back
empty), so this module adds it by wrapping one method:

    `GRPOTrainer._generate_and_score_completions(inputs)` receives the
    generation batch as a list of rows — each prompt already repeated
    `num_generations` times by TRL's RepeatSampler — and returns a dict of
    row-aligned tensors. The wrapper appends `oversample - 1` extra prompts
    (drawn from a shuffled cycle of the train set) to that list, lets TRL do
    the work in ONE call, then keeps the live groups and returns exactly as
    many rows as TRL asked for.

Doing it in a single call is what keeps this safe: every row comes from the
same padding, so selection is a row index, not tensor surgery. The price is
`oversample` times the generation compute per step; the gain is a full batch
of non-zero gradients.

If there are not enough live groups, dead ones fill the batch — the step is
then exactly what it would have been without this module, never worse.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence

ZERO_EPS = 1e-8


def select_groups(group_is_live: Sequence[bool], keep_groups: int) -> List[int]:
    """Which groups to keep, in their original order: live ones first, dead
    ones only to fill the batch. Deterministic and pure — this is the part
    that is unit-tested."""
    live = [i for i, ok in enumerate(group_is_live) if ok]
    dead = [i for i, ok in enumerate(group_is_live) if not ok]
    kept = (live + dead)[:keep_groups]
    return sorted(kept)


def _live_mask(advantages, num_generations: int) -> List[bool]:
    n_groups = advantages.shape[0] // num_generations
    out = []
    for g in range(n_groups):
        chunk = advantages[g * num_generations:(g + 1) * num_generations]
        out.append(bool(chunk.abs().max().item() > ZERO_EPS))
    return out


def _index_rows(out: Dict[str, Any], idx, n_rows: int) -> Dict[str, Any]:
    import torch

    new: Dict[str, Any] = {}
    for key, value in out.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 1 and value.shape[0] == n_rows:
            new[key] = value[idx]
        elif isinstance(value, list) and len(value) == n_rows:
            new[key] = [value[i] for i in idx.tolist()]
        else:
            new[key] = value
    return new


class SpareStream:
    """An endless, reshuffled cycle of the training set, used to refill the
    batch. It is deliberately independent of the trainer's own sampler: these
    prompts are extra work, not a reordering of the epoch."""

    def __init__(self, dataset, seed: int = 0) -> None:
        self.dataset = dataset
        self.rng = random.Random(seed)
        self._order: List[int] = []

    def _next_index(self) -> int:
        if not self._order:
            self._order = list(range(len(self.dataset)))
            self.rng.shuffle(self._order)
        return self._order.pop()

    def take(self, n_prompts: int, repeat: int) -> List[dict]:
        rows: List[dict] = []
        for _ in range(n_prompts):
            example = self.dataset[self._next_index()]
            rows.extend([dict(example) for _ in range(repeat)])
        return rows


def enable_dynamic_sampling(trainer, oversample: float = 1.5, seed: int = 0,
                            log=print):
    """Patch `trainer` in place. Returns the stats dict it updates."""
    import torch

    if getattr(trainer, "_dapo_patched", False):
        return trainer._dapo_stats
    world = getattr(trainer.accelerator, "num_processes", 1)
    if world > 1:
        raise RuntimeError(
            "dynamic sampling is written for a single process: the rows TRL "
            "returns are already sliced per process, so dropping groups here "
            "would desynchronise the ranks. Run on one GPU or extend this.")

    orig = trainer._generate_and_score_completions
    spare = SpareStream(trainer.train_dataset, seed)
    stats = {"steps": 0, "live_groups": 0, "total_groups": 0, "refilled": 0}

    def wrapped(inputs):
        ng = trainer.num_generations
        n_rows = len(inputs)
        if n_rows % ng != 0 or not trainer.model.training:
            return orig(inputs)          # eval batches are not resampled
        n_groups = n_rows // ng
        n_extra = max(0, int(round(n_groups * (oversample - 1.0))))
        batch = list(inputs) + spare.take(n_extra, ng) if n_extra else list(inputs)
        out = orig(batch)

        total_rows = out["advantages"].shape[0]
        if total_rows != len(batch):     # multi-process slicing or a TRL change
            log("[dapo] unexpected row count from TRL "
                f"({total_rows} for {len(batch)} inputs) — dynamic sampling off")
            return out if total_rows == n_rows else orig(inputs)

        live = _live_mask(out["advantages"], ng)
        keep = select_groups(live, n_groups)
        idx = torch.tensor([g * ng + i for g in keep for i in range(ng)],
                           device=out["advantages"].device)
        new = _index_rows(out, idx, total_rows)

        # the loss is normalised by the number of completion tokens in the
        # batch, so it has to be recomputed for the batch we actually return
        mask = new.get("completion_mask")
        if mask is not None:
            loss_mask = mask if new.get("tool_mask") is None else mask * new["tool_mask"]
            new["num_items_in_batch"] = loss_mask.sum()

        n_live_kept = sum(1 for g in keep if live[g])
        stats["steps"] += 1
        stats["live_groups"] += sum(live)
        stats["total_groups"] += len(live)
        stats["refilled"] += max(0, n_live_kept - sum(live[:n_groups]))
        try:
            trainer._metrics["train"]["dapo/live_group_frac"].append(
                sum(live) / max(1, len(live)))
            trainer._metrics["train"]["dapo/kept_live_frac"].append(
                n_live_kept / max(1, n_groups))
        except Exception:
            pass
        return new

    trainer._generate_and_score_completions = wrapped
    trainer._dapo_patched = True
    trainer._dapo_stats = stats
    log(f"[dapo] dynamic sampling on: oversample x{oversample} "
        f"({trainer.num_generations} generations per prompt)")
    return stats
