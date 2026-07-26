"""
Measures real LoRA adapter swap latency vs full model CPU->GPU reload.
Run this once before plotting; results are saved to swap_latency_results.json.
"""
import sys
import os
import time
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2.5-0.5B"
NUM_ADAPTERS = 8
LORA_TRIALS = 200
RELOAD_TRIALS = 3


def measure_lora_swap():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/2] LoRA set_adapter() latency  ({LORA_TRIALS} trials, {NUM_ADAPTERS} adapters)...")

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map=device, torch_dtype=torch.float16)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg, adapter_name="adapter_0")
    for i in range(1, NUM_ADAPTERS):
        model.add_adapter(f"adapter_{i}", cfg)

    # warmup
    for i in range(20):
        model.set_adapter(f"adapter_{i % NUM_ADAPTERS}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for t in range(LORA_TRIALS):
        dst = (t + 1) % NUM_ADAPTERS
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.set_adapter(f"adapter_{dst}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    result = {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "median_ms": float(np.median(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "trials": LORA_TRIALS,
    }
    print(f"   mean={result['mean_ms']:.4f}ms  median={result['median_ms']:.4f}ms  "
          f"std={result['std_ms']:.4f}ms  min={result['min_ms']:.4f}ms")

    del model, base
    torch.cuda.empty_cache()
    return result


def measure_full_reload():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[2/2] Full model CPU→GPU transfer ({RELOAD_TRIALS} trials)...")

    times = []
    for t in range(RELOAD_TRIALS):
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="cpu", torch_dtype=torch.float16)
        param_mb = sum(p.numel() for p in model.parameters()) * 2 / 1e6

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model = model.to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        times.append(elapsed_ms)
        print(f"   trial {t+1}: {elapsed_ms:.1f}ms  ({param_mb:.0f} MB transferred)")
        del model
        torch.cuda.empty_cache()

    result = {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "median_ms": float(np.median(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "trials": RELOAD_TRIALS,
        "model_mb": param_mb,
    }
    print(f"   mean={result['mean_ms']:.1f}ms  std={result['std_ms']:.1f}ms")
    return result


def main():
    print(f"=== Context-Switch Latency Benchmark  model={MODEL_ID} ===")
    lora = measure_lora_swap()
    full = measure_full_reload()

    ratio = full["mean_ms"] / lora["mean_ms"]
    print(f"\n{'='*55}")
    print(f"LoRA adapter swap (set_adapter):  {lora['mean_ms']:.4f} ms ± {lora['std_ms']:.4f} ms")
    print(f"Full model CPU→GPU reload:        {full['mean_ms']:.1f} ms ± {full['std_ms']:.1f} ms")
    print(f"Speedup:                          {ratio:.0f}× faster with LoRA")

    out = {
        "model": MODEL_ID,
        "lora_swap": lora,
        "full_reload": full,
        "speedup_ratio": ratio,
    }
    with open("swap_latency_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved → swap_latency_results.json")


if __name__ == "__main__":
    main()
