"""Evaluation package for the v6 generation (ADR 0007).

  rule_probe.py  — can the model read the board? (liberties, atari, capture,
                   legality, legal-move set, next state)
  topk_eval.py   — KataGo top-1/3/10 agreement + the v5 core reward on the 502
                   held-out positions
  ladder.py      — full games vs the random bot and GnuGo levels 1 and 10
  callbacks.py   — the three above, as transformers TrainerCallbacks
  rule_tasks.py  — the questions themselves, shared with the rules-SFT
                   generator so the probe measures exactly what was trained
"""
