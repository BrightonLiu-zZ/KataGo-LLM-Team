"""Cooperative pause for long training runs (ADR 0007, "Operations").

The GPU is shared and has no sudo; a co-tenant asking for the card must be
served without losing days of training. `jobctl.sh pause <stage>` touches
``<output_dir>/PAUSE``; this callback notices it at the end of the current
optimizer step, forces a checkpoint, stops the trainer and lets the process
exit 0. `jobctl.sh resume <stage>` removes the flag and relaunches with
``RESUME_FROM=auto`` + ``WANDB_RESUME=allow``, so the W&B curve stays
continuous and at most one step of progress is lost.

Two details that matter:

* The trainer script must NOT run its final ``save_model()`` after a pause —
  that would write a half-trained model over the stage's final artefact. Use
  ``callback.paused`` (or the module-level ``pause_requested(output_dir)``)
  to skip it.
* ``run_with_restart.sh`` must see the flag and *not* relaunch, otherwise the
  wrapper undoes the pause immediately.
"""
from __future__ import annotations

import os

from transformers import TrainerCallback

PAUSE_FLAG = "PAUSE"
PAUSED_MARKER = "PAUSED"


def pause_flag_path(output_dir: str) -> str:
    return os.path.join(output_dir, PAUSE_FLAG)


def pause_requested(output_dir: str) -> bool:
    return os.path.exists(pause_flag_path(output_dir))


class PauseCallback(TrainerCallback):
    """Stop-and-checkpoint when ``<output_dir>/PAUSE`` appears."""

    def __init__(self, output_dir: str, log=print) -> None:
        self.output_dir = output_dir
        self.log = log
        self.paused = False
        self.paused_at_step = None

    # The flag is also honoured between evaluations/epochs so that a pause
    # during a long eval takes effect as soon as the eval is over.
    def _check(self, state, control):
        if self.paused or not pause_requested(self.output_dir):
            return control
        self.paused = True
        self.paused_at_step = int(state.global_step)
        control.should_save = True
        control.should_training_stop = True
        self.log(f"[pause] PAUSE flag seen — saving checkpoint and stopping at "
                 f"step {self.paused_at_step}")
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with open(os.path.join(self.output_dir, PAUSED_MARKER), "w") as f:
                f.write(f"{self.paused_at_step}\n")
        except OSError:
            pass
        return control

    def on_step_end(self, args, state, control, **kwargs):
        return self._check(state, control)

    def on_evaluate(self, args, state, control, **kwargs):
        return self._check(state, control)
