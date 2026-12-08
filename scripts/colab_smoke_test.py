#!/usr/bin/env python3
"""Ephemeral Colab CLI smoke test & torch.compile bfloat16 benchmark for brain-hydra."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import torch


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0), flush=True)

    repo_dir = "/content/brain-hydra"
    if not os.path.exists(repo_dir):
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/markschatza/brain-hydra.git", repo_dir])
    else:
        run_cmd(["git", "-C", repo_dir, "pull", "--ff-only"])

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", repo_dir, "--no-deps"])
    run_cmd([sys.executable, f"{repo_dir}/tests/test_hydra.py"])

    sys.path.insert(0, f"{repo_dir}/src")
    from brain_hydra import BrainHydraClassifier, BrainTransformerClassifier

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    B, T = 64, 106
    x = torch.randn(B, T, 35, 3, 6, device=device)
    vm = torch.ones(B, 35, 3, device=device)

    print(f"\n=== Benchmark (B={B}, T={T}, dtype={dtype}) ===", flush=True)
    for name, cls in [("Hydra", BrainHydraClassifier), ("Transformer", BrainTransformerClassifier)]:
        for mode, use_compile in [("eager", False), ("compiled", True)]:
            m = cls().to(device)
            fn = torch.compile(m) if use_compile else m
            torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                with torch.amp.autocast("cuda", dtype=dtype):
                    y = fn(x, vm)
                y.sum().backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(30):
                with torch.amp.autocast("cuda", dtype=dtype):
                    y = fn(x, vm)
                y.sum().backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 30 * 1000.0
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            est_5fold = ms * 15 * 60 * 5 / 1000.0
            print(
                f"  {name:11s} ({mode:8s}): {ms:6.2f} ms/batch | peak VRAM={vram_mb:6.1f} MB | est 5-fold (60ep): ~{est_5fold:5.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
