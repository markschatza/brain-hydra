#!/usr/bin/env python3
"""Benchmark Chunked O(T) Hydra vs Dense O(T^2) Hydra vs SDPA Transformer on RX 7900 GRE."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from brain_hydra.hydra import HydraBlock
from brain_hydra.model import TransformerBlock

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "scaling_benchmark.json"


def bench_one(layers: nn.ModuleList, B: int, T: int, device: torch.device) -> tuple[float | None, float | None]:
    x = torch.randn(B, T, 128, device=device, requires_grad=True)
    try:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(8):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = x
                for lyr in layers:
                    y = lyr(y)
                loss = y.pow(2).mean()
            loss.backward()
            layers.zero_grad(set_to_none=True)
            x.grad = None
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(25):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = x
                for lyr in layers:
                    y = lyr(y)
                loss = y.pow(2).mean()
            loss.backward()
            layers.zero_grad(set_to_none=True)
            x.grad = None
        torch.cuda.synchronize()
        ms = ((time.perf_counter() - t0) / 25.0) * 1000.0
        vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
        return round(ms, 2), round(vram, 1)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None


def main() -> None:
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    configs = [(32, 106), (16, 256), (8, 512), (4, 1024), (2, 2048)]
    rows = []

    print(f"=== Scaling Benchmark on {gpu_name} (4 temporal layers, d_model=128, bf16) ===", flush=True)
    for B, T in configs:
        row = {"B": B, "T": T}
        for key, builder in [
            ("hydra_chunked", lambda: nn.ModuleList([HydraBlock(128, 16, 32, 2, 5, chunk_size=64, use_chunked=True, dropout=0.1) for _ in range(4)])),
            ("hydra_dense", lambda: nn.ModuleList([HydraBlock(128, 16, 32, 2, 5, use_chunked=False, dropout=0.1) for _ in range(4)])),
            ("transformer_sdpa", lambda: nn.ModuleList([TransformerBlock(128, n_heads=4, mlp_ratio=4.145, dropout=0.1) for _ in range(4)])),
        ]:
            layers = builder().to(device)
            ms, vram = bench_one(layers, B, T, device)
            row[f"{key}_ms"] = ms
            row[f"{key}_vram_mb"] = vram
            del layers
            torch.cuda.empty_cache()
        rows.append(row)
        print(
            f"  B={B:2d}, T={T:4d} | Chunked Hydra: {str(row['hydra_chunked_ms']):>6s} ms ({str(row['hydra_chunked_vram_mb']):>6s} MB) "
            f"| Dense Hydra: {str(row['hydra_dense_ms']):>6s} ms ({str(row['hydra_dense_vram_mb']):>6s} MB) "
            f"| Transformer: {str(row['transformer_sdpa_ms']):>6s} ms ({str(row['transformer_sdpa_vram_mb']):>6s} MB)",
            flush=True,
        )

    with open(RESULTS_PATH, "w") as f:
        json.dump({"device": gpu_name, "rows": rows}, f, indent=2)
    print(f"Saved scaling benchmark -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
