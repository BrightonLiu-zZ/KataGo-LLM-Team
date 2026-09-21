"""Merge a v6 SFT LoRA into the base weights.

exp06c trains a fresh r=16 LoRA on top of the *merged* Stage 2 model, so the
vLLM weight-sync path is exactly the one v5 debugged (a stacked adapter would
be new, untested ground — and trl#5312 cost this project two dead runs).
The merged model is also the deployment candidate: it is what
`export_gguf_model_v4.sh` would quantize.

    python src/model_training/merge_sft_v6.py \
        --adapter runs/Qwen3-8B-SFT-Go-v6b --out runs/Qwen3-8B-SFT-Go-v6b-merged

Runs inside the training container. The output is ~16 GB in bf16.
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-8B"


def newest_adapter(run_dir: str) -> str:
    if os.path.exists(os.path.join(run_dir, "adapter_model.safetensors")):
        return run_dir
    cks = [d for d in os.listdir(run_dir) if d.startswith("checkpoint-")]
    if not cks:
        raise SystemExit(f"no adapter in {run_dir}")
    return os.path.join(run_dir, max(cks, key=lambda d: int(d.split("-")[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default="runs/Qwen3-8B-SFT-Go-v6b")
    ap.add_argument("--out", default="runs/Qwen3-8B-SFT-Go-v6b-merged")
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()

    adapter = newest_adapter(args.adapter)
    print(f"merging {adapter} into {args.base} -> {args.out}")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                 trust_remote_code=True)
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(args.out)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
