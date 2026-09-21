"""
GRPO training script v6 (exp06c) — Qwen3-8B for 9x9 Go, ADR 0007 Stage 3.

What is inherited from v5 (ADR 0006, and the three flatlines it cost to learn
them): vLLM colocate with sleep mode OFF, the FlashInfer backend injection,
`scale_rewards="group"`, `vllm_importance_sampling_mode="token_truncate"`,
`epsilon_high=0.28`, `num_generations=16`, grad_accum 8, adaptive entropy,
resume support and the restart wrapper.

What is new:

  * the policy starts from the **merged exp06b weights** (rules SFT then play
    SFT), not from the raw base model — the whole point of the generation is
    that RL cannot install rules the base cannot execute
    (docs/EXP06-EVIDENCE.md §5a). A fresh r=16 LoRA is trained on top, so the
    vLLM weight-sync path is byte-for-byte the one v5 debugged.
  * `reward_v6`: format / legality / move tier / engine-verified process term.
    The v5 reasoning layer (mention, length, dedup) is deleted.
  * DAPO **dynamic sampling** (`dapo_sampling.py`): groups whose 16 generations
    tie are replaced instead of carried. TRL 1.9.2 has no such knob; this is a
    wrapper around `_generate_and_score_completions`.
  * temperature 1.0 (the output is a fixed template now), max completion 384.
  * behavioural evals every 500 steps — top-k, rule probe, and a 20-game ladder
    against the random bot and GnuGo L1 (`src/eval/callbacks.py`). exp05c
    logged a healthy reward for 6,000 steps while playing at random; a reward
    curve alone cannot see that.

Run through the control plane (pausable, restartable):

    bash src/model_training/jobctl.sh start grpo

Pre-flight first — the 30 minutes that would have saved exp05 and exp05b
(CLAUDE.md, "the flatline family"): ten steps from the SFT weights, ten more
from a checkpoint of this run, and check `importance_sampling_ratio/mean`:

    PREFLIGHT=1 python src/model_training/train_grpo_v6.py
    PREFLIGHT=1 PREFLIGHT_INIT=runs/Qwen3-8B-GRPO-Go-v6c/checkpoint-200 \
        python src/model_training/train_grpo_v6.py
"""
import json
import os
import random
import sys
from dataclasses import fields as dc_fields
from datetime import datetime

os.environ.setdefault("WANDB_ENTITY", "brighton_zz-uc-san-diego")
os.environ.setdefault("WANDB_PROJECT", "huggingface")

TRAIN_DATASET_PATH = "data/grpo_positions_v6_train.jsonl"
EVAL_DATASET_PATH = "data/eval_positions_v6.jsonl"
# Stage 2's merged weights. Produced by merge_sft_v6.py after exp06b.
MODEL_NAME = os.environ.get("V6_BASE_MODEL", "runs/Qwen3-8B-SFT-Go-v6b-merged")
OUTPUT_DIR = "runs/Qwen3-8B-GRPO-Go-v6c2"
LOG_FILE = "src/model_training/logs/grpo_training_rollouts_v6c2.jsonl"

USE_VLLM = True
SCORE_LOSS = os.environ.get("SCORE_LOSS", "").strip().lower() in {"1", "true", "yes"}
PREFLIGHT = os.environ.get("PREFLIGHT", "").strip().lower() in {"1", "true", "yes"}
PREFLIGHT_INIT = os.environ.get("PREFLIGHT_INIT", "").strip() or None
DAPO_OVERSAMPLE = float(os.environ.get("DAPO_OVERSAMPLE", "1.5"))

if PREFLIGHT:
    OUTPUT_DIR = "runs/preflight-grpo-v6"
    LOG_FILE = "src/model_training/logs/preflight_rollouts_v6.jsonl"

if "--print-output-dir" in sys.argv:
    print(OUTPUT_DIR)
    raise SystemExit(0)

_resume_env = os.environ.get("RESUME_FROM", "").strip()
RESUME_FROM = (
    True if _resume_env.lower() in {"auto", "1", "true"}
    else (_resume_env or None)
)

from datasets import load_dataset          # noqa: E402
from peft import LoraConfig, PeftModel     # noqa: E402
import torch                               # noqa: E402
import trl                                 # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import GRPOConfig, GRPOTrainer    # noqa: E402

sys.path.insert(0, os.path.join(os.getcwd(), "src", "rank_eval"))
sys.path.insert(0, os.path.join(os.getcwd(), "src"))

from dapo_sampling import enable_dynamic_sampling  # noqa: E402
from pause_callback import PauseCallback, pause_requested  # noqa: E402
from play_v6 import SYSTEM_PROMPT_V6, parse_completion  # noqa: E402
import reward_v6  # noqa: E402

if USE_VLLM:
    # vLLM's bundled flash-attention has PTX-only sm_120 kernels, which the
    # host's CUDA 12.8 driver cannot JIT (needs >=12.9). FlashInfer instead
    # JIT-compiles SASS with the container's CUDA 12.9 toolchain. TRL exposes
    # no engine kwarg for the backend, so inject it into the LLM class TRL
    # instantiates. (Unchanged from v5.)
    import trl.generation.vllm_generation as _vllm_gen
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    _OrigLLM = _vllm_gen.LLM

    def _llm_with_flashinfer(*args, **kwargs):
        kwargs.setdefault("attention_backend", AttentionBackendEnum.FLASHINFER)
        llm = _OrigLLM(*args, **kwargs)
        # Belt and braces for trl#5312: with sleep mode off TRL never calls
        # reload_weights, but if that ever changes, reloading the base model
        # from disk mid-run would silently freeze the policy (exp05b).
        _orig_rpc = llm.collective_rpc

        def _rpc_no_reload(method, *a, **k):
            if method == "reload_weights":
                return None
            return _orig_rpc(method, *a, **k)

        llm.collective_rpc = _rpc_no_reload
        return llm

    _vllm_gen.LLM = _llm_with_flashinfer


# ================= 2. Rewards =================

class BatchScorer:
    """TRL calls every reward function with the same batch. Scoring a
    completion means parsing a board and re-deriving its groups, so the batch
    is scored once and each layer reads its component."""

    def __init__(self, score_loss: bool = False) -> None:
        self.score_loss = score_loss
        self._key = None
        self._scores = None

    def scores(self, prompts, completions, katago_evals):
        key = (hash(tuple(prompts)), hash(tuple(completions)))
        if key != self._key:
            self._scores = [
                reward_v6.total_reward(p, c, e if isinstance(e, dict) else {},
                                       self.score_loss)
                for p, c, e in zip(prompts, completions, katago_evals)
            ]
            self._key = key
        return self._scores


SCORER = BatchScorer(SCORE_LOSS)


def format_reward_func(prompts, completions, katago_evals, **kwargs):
    return [s["format"] for s in SCORER.scores(prompts, completions, katago_evals)]


def legality_reward_func(prompts, completions, katago_evals, **kwargs):
    return [s["legality"] for s in SCORER.scores(prompts, completions, katago_evals)]


def move_tier_reward_func(prompts, completions, katago_evals, **kwargs):
    return [s["tier"] for s in SCORER.scores(prompts, completions, katago_evals)]


def process_reward_func(prompts, completions, katago_evals, **kwargs):
    return [s["process"] for s in SCORER.scores(prompts, completions, katago_evals)]


def score_loss_reward_func(prompts, completions, katago_evals, **kwargs):
    return [s.get("score_loss", 0.0)
            for s in SCORER.scores(prompts, completions, katago_evals)]


def logging_reward_func(prompts, completions, katago_evals, **kwargs):
    """Non-scoring. Writes one sampled rollout per batch with the per-group
    reward std computed here — TRL's own `frac_reward_zero_std` is only
    comparable across runs that share `scale_rewards` (CLAUDE.md)."""
    scores = SCORER.scores(prompts, completions, katago_evals)
    spans = reward_v6.group_spans(list(prompts))
    stds = [reward_v6.group_reward_std([scores[i]["total"] for i in span])
            for span in spans]
    zero_std_frac = sum(1 for s in stds if s <= 1e-9) / max(1, len(stds))

    idx = random.randint(0, len(completions) - 1)
    parsed = parse_completion(completions[idx])
    entry = {
        "timestamp": datetime.now().isoformat(),
        "board_state_prompt": prompts[idx],
        "model_generation": completions[idx],
        "extracted_move": parsed["move"],
        "fields_present": {k: parsed[k] is not None
                           for k in ("groups", "threats", "candidates", "plan")},
        "reward_breakdown": scores[idx],
        "group_reward_std_mean": round(sum(stds) / max(1, len(stds)), 6),
        "frac_group_zero_std": round(zero_std_frac, 4),
        "n_groups": len(spans),
    }
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return [0.0] * len(completions)


# ================= 3. Config =================

REQUIRED_KNOBS = {
    "epsilon_high", "scale_rewards", "temperature",
    "use_adaptive_entropy", "entropy_target",
    "vllm_importance_sampling_mode",
}

CONFIG = dict(
    output_dir=OUTPUT_DIR,
    # TRL's create_model_from_path documents "if not explicitly set, dtype
    # defaults to 'float32'", and the script hands it a path, so every v6 run
    # up to and including exp06c run 1 loaded the 8B policy in fp32: 32.8 GB
    # where 16.4 GB would do. `bf16=True` only drives autocast, it does not
    # change how the weights are stored. The base is frozen under LoRA so it
    # never needed fp32 master weights, and vLLM was always sampling from bf16
    # weights anyway -- loading bf16 here makes trainer and sampler agree.
    model_init_kwargs=dict(dtype="bfloat16"),
    run_name="exp06c2-grpo-v6",
    learning_rate=3e-6,   # run 1: grad_norm 0.045, clip region 9e-5 -> trust region never engaged
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=100,
    max_steps=4000,                 # ~3 GPU days at the measured step time
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    per_device_train_batch_size=4,   # 40 GB cap: activations+logits scale with this
    num_generations=16,
    gradient_accumulation_steps=16,  # 4 prompts x 16 generations = 64 completions / step
    max_completion_length=384,      # the template is ~200 tokens
    temperature=1.15,               # run 1 sampled at entropy 0.117: the mode never moved
    epsilon=0.2,
    epsilon_high=0.28,
    scale_rewards="group",
    loss_type="dapo",
    beta=0.0,
    use_adaptive_entropy=True,
    # NOT v5's 0.5. That target was calibrated on exp04's free-form REASONING
    # prose at temperature 1.15; v6 emits an engine-derived template at
    # temperature 1.0 whose natural entropy is ~0.10, and most of its fields
    # have exactly one correct value. The first exp06c launch inherited 0.5:
    # the controller pushed entropy_coef to its ceiling of 1.0 by step 210 and
    # dragged entropy 0.10 -> 0.51 by step 410, taking the policy with it —
    # move tier 0.445 -> 0.369, format 0.100 -> 0.092, legality 0.300 -> 0.276,
    # and on the held-out set the legal-move rate fell 1.000 -> 0.335 and
    # top-1 0.356 -> 0.155. Set just above the natural entropy: enough headroom
    # that a genuine collapse still triggers the controller, not enough to ask
    # the model to randomise "C3 has 1 liberty". See docs/EXP06-EVIDENCE.md §10.
    entropy_target=0.12,
    entropy_coef=0.01,
    entropy_coef_delta=0.005,
    eval_strategy="steps",
    eval_steps=500,
    per_device_eval_batch_size=16,
    logging_steps=10,
    bf16=True,
    save_steps=200,                 # fresh run: this is the value that sticks
    save_total_limit=6,
    report_to="wandb",
    use_vllm=USE_VLLM,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.2,
    vllm_max_model_length=1152,     # prompt <=518 + 384 completion + slack
    vllm_enable_sleep_mode=False,   # ADR 0006 Amendment 5
    vllm_importance_sampling_mode="token_truncate",
)

if PREFLIGHT:
    CONFIG.update(run_name="preflight-grpo-v6", max_steps=10, warmup_steps=0,
                  eval_strategy="no", save_steps=1000, logging_steps=1,
                  report_to="none")


def build_config():
    valid = {f.name for f in dc_fields(GRPOConfig)}
    unknown = set(CONFIG) - valid
    missing_required = unknown & REQUIRED_KNOBS
    if missing_required:
        raise RuntimeError(
            f"Installed TRL {trl.__version__} does not support required exp06 "
            f"knobs: {sorted(missing_required)}. Upgrade TRL instead of "
            f"dropping them.")
    if unknown:
        print(f"[warn] dropping GRPOConfig kwargs unknown to TRL {trl.__version__}: "
              f"{sorted(unknown)}")
    return GRPOConfig(**{k: v for k, v in CONFIG.items() if k in valid})


# ================= 4. Main =================

def main():
    for path, hint in [
        (TRAIN_DATASET_PATH, "Run src/data_acquiring/gen_play_sft_v6.py first."),
        (EVAL_DATASET_PATH, "Run src/data_acquiring/gen_play_sft_v6.py first."),
    ]:
        if not os.path.exists(path):
            print(f"Error: {path} not found. {hint}")
            return
    if not os.path.exists(MODEL_NAME) and "/" in MODEL_NAME and not MODEL_NAME.startswith("Qwen"):
        print(f"Error: {MODEL_NAME} not found. Merge exp06b first "
              f"(src/model_training/merge_sft_v6.py), or set V6_BASE_MODEL.")
        return

    print(f"TRL {trl.__version__} | base {MODEL_NAME} | preflight={PREFLIGHT}")
    train_dataset = load_dataset("json", data_files=TRAIN_DATASET_PATH, split="train")
    eval_dataset = load_dataset("json", data_files=EVAL_DATASET_PATH, split="train")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    def preprocess_function(examples):
        prompts = []
        for user_p in examples["user_prompt"]:
            messages = [{"role": "system", "content": SYSTEM_PROMPT_V6},
                        {"role": "user", "content": user_p}]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False))          # ADR 0003
        return {"prompt": prompts}

    train_dataset = train_dataset.map(preprocess_function, batched=True)
    eval_dataset = eval_dataset.map(preprocess_function, batched=True)

    peft_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM", lora_dropout=0.05, bias="none",
    )
    model = MODEL_NAME
    if PREFLIGHT_INIT:
        # The CLAUDE.md pre-flight: the same ten steps, but with generation
        # seeing a *trained* adapter. If the reward level is identical, the
        # sampler is not seeing the trained weights (exp05b).
        print(f"[preflight] initialising from adapter {PREFLIGHT_INIT}")
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16,
                                                    trust_remote_code=True)
        model = PeftModel.from_pretrained(base, PREFLIGHT_INIT, is_trainable=True)
        peft_config = None

    reward_funcs = [format_reward_func, legality_reward_func, move_tier_reward_func,
                    process_reward_func]
    if SCORE_LOSS:
        reward_funcs.append(score_loss_reward_func)
    reward_funcs.append(logging_reward_func)

    callbacks = [PauseCallback(OUTPUT_DIR)]
    if not PREFLIGHT:
        try:
            from eval.callbacks import build_grpo_callbacks
            callbacks += build_grpo_callbacks(OUTPUT_DIR, every_steps=500)
        except ImportError as e:
            print(f"[warn] no eval callbacks ({e})")

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=build_config(),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    if DAPO_OVERSAMPLE > 1.0:
        enable_dynamic_sampling(trainer, DAPO_OVERSAMPLE)

    print("Starting GRPO (v6 / exp06c)")
    print(f"  Train: {TRAIN_DATASET_PATH} ({len(train_dataset)} prompts)")
    print(f"  Eval:  {EVAL_DATASET_PATH} ({len(eval_dataset)} prompts)")
    print(f"  Reward: format+legality+tier+process"
          f"{'+score_loss' if SCORE_LOSS else ''}")
    if RESUME_FROM:
        print(f"  Resuming from: {RESUME_FROM}")
    trainer.train(resume_from_checkpoint=RESUME_FROM)

    # Peak memory, split the way the 40 GB budget has to be reasoned about:
    # torch's allocator holds the trainer (policy weights, activations,
    # logits); vLLM's KV cache and CUDA graphs live outside it, so the
    # difference against nvidia-smi is vLLM plus the CUDA context. Without
    # this split a preflight only says "too big", not which knob to turn.
    try:
        import torch as _t
        if _t.cuda.is_available():
            gb = 1024 ** 3
            print(f"[mem] torch peak allocated: {_t.cuda.max_memory_allocated() / gb:.1f} GB")
            print(f"[mem] torch peak reserved : {_t.cuda.max_memory_reserved() / gb:.1f} GB")
            free, total = _t.cuda.mem_get_info()
            print(f"[mem] device in use now   : {(total - free) / gb:.1f} GB of {total / gb:.1f} GB")
    except Exception as exc:  # never let instrumentation kill a run
        print(f"[mem] unavailable: {exc}")

    if pause_requested(OUTPUT_DIR):
        print("[pause] stopped on request — skipping final save.")
        return
    print(f"Training done. Saving to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()
