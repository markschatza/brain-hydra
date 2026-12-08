#!/usr/bin/env python3
"""Generate publication-grade Story vs. Noise and O(T) scaling plots in assets/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def plot_benchmark_progression() -> None:
    with open(RESULTS / "ablation_hydra_vs_transformer.json") as f:
        ab = json.load(f)
    with open(RESULTS / "final_ensemble_results.json") as f:
        ens = json.load(f)

    # Grouped from top to bottom: 4x5 Inner-CV Ensemble, then Single Model
    rows = [
        (
            "Brain-Transformer (4×5)",
            ens["ensemble_transformer"]["fold_auc_mean"],
            ens["ensemble_transformer"]["fold_auc_std"],
            ens["ensemble_transformer"]["oof_acc_calibrated"],
            "#1D4ED8",
            True,
            0.0,
        ),
        (
            "Brain-Hydra (4×5)",
            ens["ensemble_hydra"]["fold_auc_mean"],
            ens["ensemble_hydra"]["fold_auc_std"],
            ens["ensemble_hydra"]["oof_acc_calibrated"],
            "#0F766E",
            True,
            1.0,
        ),
        (
            "Brain-Hydra (1.13M)",
            ab["hydra"]["fold_auc_mean"],
            ab["hydra"]["fold_auc_std"],
            ab["hydra"]["oof_acc_calibrated"],
            "#14B8A6",
            True,
            2.35,
        ),
        (
            "Brain-Transformer (1.13M)",
            ab["transformer_matched"]["fold_auc_mean"],
            ab["transformer_matched"]["fold_auc_std"],
            ab["transformer_matched"]["oof_acc_calibrated"],
            "#D97706",
            False,
            3.35,
        ),
        (
            "Linear Baseline (15K)",
            0.7284,
            0.0349,
            0.6714,
            "#94A3B8",
            False,
            4.35,
        ),
    ]

    fig, ax = plt.subplots(figsize=(7.8, 3.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.6, color="#E5E7EB")

    y_pos = np.array([r[6] for r in rows])
    for label, auc, std, acc, color, is_bold, y in rows:
        ax.barh(y, auc, height=0.58, color=color, alpha=0.92, edgecolor="none", zorder=3)
        ax.errorbar(
            auc, y, xerr=std, fmt="none", ecolor="#334155", elinewidth=1.1, capsize=2.8, zorder=4
        )
        ax.text(
            auc + std + 0.008,
            y,
            f"{auc:.3f} ({acc * 100:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if is_bold else "normal",
            color="#0F172A",
        )

    ax.axhline(1.675, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=2)
    ax.text(0.895, -0.36, "4×5 Ensemble", ha="right", va="center", fontsize=7.8, color="#64748B", style="italic")
    ax.text(0.895, 1.98, "Single Model", ha="right", va="center", fontsize=7.8, color="#64748B", style="italic")

    ax.axvline(0.50, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(0.504, 4.78, "Chance", fontsize=7.6, color="#64748B", va="center", ha="left")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.0, color="#0F172A")
    ax.invert_yaxis()
    ax.set_xlim(0.48, 0.90)
    ax.set_ylim(4.95, -0.58)
    ax.set_xticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax.tick_params(axis="x", labelsize=8.6, colors="#64748B")
    ax.set_xlabel("5-Fold Unseen-Subject ROC-AUC (±1 SD)", fontsize=9.2, color="#0F172A")

    ax.set_title("Story vs. Noise Decoding (ds006545, 49 Subjects)", loc="left", pad=18, fontsize=11.2, fontweight="bold", color="#0F172A")
    ax.text(
        0.0, 1.03,
        "5-fold unseen-subject ROC-AUC (±1 SD) · calibrated OOF accuracy in parentheses",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        color="#64748B",
    )

    plt.tight_layout()
    fig.savefig(ASSETS / "benchmark_progression.png", dpi=300)
    plt.close(fig)


def plot_pod_dropout_curve() -> None:
    with open(RESULTS / "final_ensemble_results.json") as f:
        ens = json.load(f)
    with open(RESULTS / "ablation_hydra_vs_transformer.json") as f:
        ab = json.load(f)

    pcts = [0, 20, 40, 60]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    series = [
        ("Ensembled Brain-Hydra", ens["ensemble_hydra"]["dropout_curve"], "#8e44ad", "o", "-", True),
        ("Ensembled Param-Matched Transformer", ens["ensemble_transformer"]["dropout_curve"], "#2980b9", "s", "-", True),
        ("Single Clip Brain-Hydra", {k.rstrip("%"): v for k, v in ab["hydra"]["pod_dropout_stress_test"].items()}, "#e67e22", "^", "--", False),
        ("Single Clip Transformer", {k.rstrip("%"): v for k, v in ab["transformer_matched"]["pod_dropout_stress_test"].items()}, "#7f8c8d", "d", "--", False),
    ]

    for label, curve, col, marker, ls, shade in series:
        means = np.array([curve[str(p)]["auc_mean"] for p in pcts])
        stds = np.array([curve[str(p)]["auc_std"] for p in pcts])
        ax.plot(pcts, means, marker=marker, linestyle=ls, color=col, linewidth=2.2, markersize=7, label=label)
        if shade:
            ax.fill_between(pcts, means - stds, means + stds, color=col, alpha=0.14)

    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%" for p in pcts])
    ax.set_xlabel("Whole-Pod Dropout Rate at Test Time (% of 35 Optical Modules Masked)")
    ax.set_ylabel("Calibrated OOF ROC-AUC (Mean ± SD over 5 Seeds)")
    ax.set_title("Hardware Fault Tolerance: Whole-Pod Dropout Stress Test (0% → 60%)")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, loc="lower left")
    plt.tight_layout()
    fig.savefig(ASSETS / "pod_dropout_curve.png")
    plt.close(fig)


def plot_temporal_and_scalp() -> None:
    with open(RESULTS / "final_ensemble_results.json") as f:
        ens = json.load(f)
    interp = ens["ensemble_hydra"]["interpretability"]
    t_grid = np.array(interp["time_grid"])
    attn_all = np.array(interp["attn_all_mean"])
    attn_story = np.array(interp["attn_story_mean"])
    attn_noise = np.array(interp["attn_noise_mean"])

    centroids = np.array(interp["centroids"])  # (35, 3)
    modules = interp["modules"]
    pod_drops = np.array(interp["pod_auc_drop"]) * 100.0  # AUC drop in % points

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left: Temporal attention profile
    ax1.axvspan(0.0, 20.0, color="#ecf0f1", alpha=0.9, label="Audio Stimulus (0–20 s)")
    ax1.plot(t_grid, attn_story, color="#c0392b", linewidth=2.0, label="Story Trials")
    ax1.plot(t_grid, attn_noise, color="#2980b9", linewidth=2.0, label="Noise Trials")
    ax1.plot(t_grid, attn_all, color="#2c3e50", linewidth=1.6, linestyle="--", label="All Trials")
    ax1.set_xlabel("Time Relative to Stimulus Onset (s)")
    ax1.set_ylabel("Learned Temporal Attention Weight")
    ax1.set_title("Brain-Hydra Learned Temporal Attention Profile")
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25, linestyle=":")

    # Right: 2D scalp top-down projection (x vs y, nose up)
    x, y = centroids[:, 0], centroids[:, 1]
    max_abs = max(np.max(np.abs(pod_drops)), 0.05)
    sc = ax2.scatter(
        x, y, c=pod_drops, cmap="YlOrRd", s=260, edgecolors="black", linewidth=0.9,
        vmin=min(0.0, float(pod_drops.min())), vmax=max_abs, zorder=3,
    )
    # Draw approximate head circle + nose
    rad = max(np.max(np.hypot(x, y)) * 1.12, 1.0)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(rad * np.cos(theta), rad * np.sin(theta), color="#7f8c8d", linewidth=1.2, zorder=1)
    ax2.plot([-0.15 * rad, 0.0, 0.15 * rad], [rad * 0.99, rad * 1.10, rad * 0.99], color="#7f8c8d", linewidth=1.2, zorder=1)

    top_idx = np.argsort(pod_drops)[-6:]
    for i in top_idx:
        y_off = -24 if modules[i] == "M027" else 10
        ax2.annotate(
            f"{modules[i]}\n(+{pod_drops[i]:.2f}%)",
            (x[i], y[i]),
            textcoords="offset points",
            xytext=(0, y_off),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#bdc3c7", alpha=0.85),
            zorder=4,
        )

    cbar = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Leave-One-Pod-Out AUC Drop (×10⁻²)")
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.set_title("2D Scalp Pod-Importance Map (Top-Down, Nose Up)")

    plt.tight_layout()
    fig.savefig(ASSETS / "temporal_and_scalp_map.png")
    plt.close(fig)


def plot_scaling_benchmark() -> None:
    with open(RESULTS / "scaling_benchmark.json") as f:
        sc = json.load(f)
    rows = sc["rows"]
    Ts = [r["T"] for r in rows]
    c_ms = [r["hydra_chunked_ms"] for r in rows]
    d_ms = [r["hydra_dense_ms"] for r in rows]
    t_ms = [r["transformer_sdpa_ms"] for r in rows]
    c_mem = [r["hydra_chunked_vram_mb"] for r in rows]
    d_mem = [r["hydra_dense_vram_mb"] for r in rows]
    t_mem = [r["transformer_sdpa_vram_mb"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    ax1.plot(Ts, d_ms, "o--", color="#e74c3c", linewidth=2.2, label="Dense Hydra O(T²)")
    ax1.plot(Ts, c_ms, "s-", color="#8e44ad", linewidth=2.4, label="Chunked SSD Hydra O(T)")
    ax1.plot(Ts, t_ms, "^-", color="#2980b9", linewidth=2.0, label="Fused SDPA Transformer")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(Ts)
    ax1.set_xticklabels([str(t) for t in Ts])
    ax1.set_xlabel("Sequence Length T (frames @ 3.76 Hz)")
    ax1.set_ylabel("Fwd + Bwd Step Latency (ms)")
    ax1.set_title("Latency Scaling (RX 7900 GRE, bf16)")
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(frameon=False, loc="upper left")
    speedup = d_ms[-1] / c_ms[-1]
    ax1.annotate(
        f"{speedup:.1f}× faster\nat T=2,048",
        xy=(Ts[-1], c_ms[-1]),
        xytext=(Ts[-2] * 0.72, c_ms[-1] + 42),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#8e44ad",
    )

    ax2.plot(Ts, d_mem, "o--", color="#e74c3c", linewidth=2.2, label="Dense Hydra O(T²)")
    ax2.plot(Ts, c_mem, "s-", color="#8e44ad", linewidth=2.4, label="Chunked SSD Hydra O(T)")
    ax2.plot(Ts, t_mem, "^-", color="#2980b9", linewidth=2.0, label="Fused SDPA Transformer")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(Ts)
    ax2.set_xticklabels([str(t) for t in Ts])
    ax2.set_xlabel("Sequence Length T (frames @ 3.76 Hz)")
    ax2.set_ylabel("Peak Allocated VRAM (MB)")
    ax2.set_title("Peak Memory Scaling (RX 7900 GRE, bf16)")
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.legend(frameon=False, loc="upper left")
    mem_ratio = d_mem[-1] / c_mem[-1]
    ax2.annotate(
        f"{mem_ratio:.1f}× less VRAM\n({c_mem[-1]:.0f} MB vs {d_mem[-1]:.0f} MB)",
        xy=(Ts[-1], c_mem[-1]),
        xytext=(Ts[-3] * 0.9, c_mem[-1] + 1800),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#8e44ad",
    )

    plt.tight_layout()
    fig.savefig(ASSETS / "scaling_benchmark.png")
    plt.close(fig)


def main() -> None:
    plot_benchmark_progression()
    plot_pod_dropout_curve()
    plot_temporal_and_scalp()
    plot_scaling_benchmark()
    print("Generated all 4 plots in assets/ successfully.")


if __name__ == "__main__":
    main()
