"""Measure real CPU throughput on this machine for tiny LoRA / Cartridge steps.

Provides empirical timing estimates (no guesswork) so we know whether training
small LoRA adapters or Cartridges on a legacy AVX1 CPU
takes tens of minutes or tens of hours.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    torch.set_num_threads(max(1, min((os.cpu_count() or 4) // 2, 16)))
    # 1. Pure NumPy KVTC/Direct-Sum speed check (AVX1)
    t0 = time.perf_counter()
    a = np.random.default_rng(42).standard_normal((16, 2048)).astype(np.float32)
    b = np.random.default_rng(43).standard_normal((2048, 16)).astype(np.float32)
    x = np.random.default_rng(44).standard_normal((2048, 128)).astype(np.float32)
    for _ in range(50):
        _ = (b @ a) @ x
    numpy_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    # 2. PyTorch CPU single transformer-block LoRA forward+backward proxy
    # Proxy for Inkling-2-Mini (d_model=2048, 1 layer of ~16-24 layers, seq_len=512, r=16)
    d_model = 2048
    seq_len = 512
    rank = 16
    w_frozen = torch.randn(d_model, d_model, dtype=torch.float32)
    lora_a = torch.randn(rank, d_model, dtype=torch.float32, requires_grad=True)
    lora_b = torch.zeros(d_model, rank, dtype=torch.float32, requires_grad=True)
    inp = torch.randn(1, seq_len, d_model, dtype=torch.float32)

    # Warmup
    out = inp @ w_frozen.T + (inp @ lora_a.T) @ lora_b.T
    out.pow(2).mean().backward()
    lora_a.grad = None
    lora_b.grad = None

    iters = 5
    t1 = time.perf_counter()
    for _ in range(iters):
        out = inp @ w_frozen.T + (inp @ lora_a.T) @ lora_b.T
        loss = out.pow(2).mean()
        loss.backward()
        lora_a.grad = None
        lora_b.grad = None
    single_proj_ms = (time.perf_counter() - t1) * 1000.0 / iters

    # A full ~2B-4B model (like Inkling-2-Mini) has ~4 projections x 24 layers = ~96 linear blocks
    # plus MLP (~3x larger) + attention + lm_head (~4x total factor vs 96 square projections)
    est_step_sec_2b = (single_proj_ms * 96 * 3.0) / 1000.0
    est_300_steps_hours_2b = (est_step_sec_2b * 300) / 3600.0

    # A 27B model (Qwen3.8-27B) is ~10x more FLOPs per step
    est_300_steps_hours_27b = est_300_steps_hours_2b * 10.0

    report = {
        "cpu": platform.processor(),
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "numpy_direct_sum_ms_per_call": round(numpy_ms, 3),
        "torch_single_2048x2048_lora_fwd_bwd_ms": round(single_proj_ms, 2),
        "est_step_sec_small_2b_model_seq512": round(est_step_sec_2b, 2),
        "est_300_steps_hours_small_2b_model": round(est_300_steps_hours_2b, 2),
        "est_300_steps_hours_27b_model": round(est_300_steps_hours_27b, 2),
        "recommendation": (
            "SKIP_CPU_TRAINING_USE_CUDA_GPU"
            if est_300_steps_hours_2b > 1.0
            else "CPU_TINY_LORA_FEASIBLE"
        ),
    }
    out_path = Path("artifacts/receipts/cpu_training_feasibility_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
