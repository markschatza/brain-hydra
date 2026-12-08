#!/usr/bin/env python3
"""Generate publication-grade Brain Age evaluation plots in assets/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def plot_progression(lin: dict, neu: dict) -> None:
    m_lin = lin["models"]
    m_neu = neu["models"]
    win_par = neu["best_paradigm"]

    entries = [
        ("Dummy Mean\n(Age Baseline)", m_lin["dummy_mean"]["subject"]["mae"], m_lin["dummy_mean"]["subject"]["pearson_r"], "#95a5a6"),
        ("Ridge Linear\n(ts_filt)", m_lin["ridge_ts_filt"]["subject"]["mae"], m_lin["ridge_ts_filt"]["subject"]["pearson_r"], "#7f8c8d"),
        ("Ridge Linear\n(ts_hp Spectral + FC)", m_lin["ridge_ts_hp_plus_fc"]["subject"]["mae"], m_lin["ridge_ts_hp_plus_fc"]["subject"]["pearson_r"], "#34495e"),
        (
            f"Param-Matched Transformer\n({win_par})",
            m_neu[f"{win_par}_transformer"]["subject"]["mae"],
            m_neu[f"{win_par}_transformer"]["subject"]["pearson_r"],
            "#3498db",
        ),
        (
            f"Brain-Hydra\n({win_par})",
            m_neu[f"{win_par}_hydra"]["subject"]["mae"],
            m_neu[f"{win_par}_hydra"]["subject"]["pearson_r"],
            "#e67e22",
        ),
        (
            "Ensembled Transformer\n(4x5 Inner-CV)",
            m_neu["ensemble_transformer"]["subject"]["mae"],
            m_neu["ensemble_transformer"]["subject"]["pearson_r"],
            "#1f618d",
        ),
        (
            "Ensembled Brain-Hydra\n(4x5 Inner-CV)",
            m_neu["ensemble_hydra"]["subject"]["mae"],
            m_neu["ensemble_hydra"]["subject"]["pearson_r"],
            "#8e44ad",
        ),
    ]
    if "hybrid_ridge_hydra" in m_neu:
        entries.append(
            (
                "Hybrid Ensemble\n(Ridge + Brain-Hydra)",
                m_neu["hybrid_ridge_hydra"]["subject"]["mae"],
                m_neu["hybrid_ridge_hydra"]["subject"]["pearson_r"],
                "#27ae60",
            )
        )

    labels = [e[0] for e in entries]
    maes = [e[1] for e in entries]
    rs = [e[2] for e in entries]
    colors = [e[3] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)
    y = np.arange(len(entries))

    ax1.barh(y, maes, color=colors, alpha=0.90, edgecolor="black", linewidth=0.6)
    ax1.set_xlim(0, max(maes) * 1.18)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Subject-Level MAE (Years, Lower is Better)")
    ax1.set_title("Brain Age Error (MAE in Years)")
    for i, m in enumerate(maes):
        ax1.text(m + 0.2, i, f"{m:.2f} yr", va="center", fontsize=9, fontweight="bold")

    ax2.barh(y, rs, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
    ax2.axvline(0.0, color="#bdc3c7", linestyle="--", linewidth=1)
    ax2.set_xlim(min(-0.15, min(rs) - 0.1), 1.0)
    ax2.set_xlabel("Subject-Level Pearson r (Higher is Better)")
    ax2.set_title("Predicted vs. Chronological Age Correlation (r)")
    for i, r in enumerate(rs):
        ax2.text(max(r, 0.0) + 0.02, i, f"r = {r:.3f}", va="center", fontsize=9, fontweight="bold")

    fig.suptitle("Brain Age Prediction Progression (ds006545, 49 Subjects, Strict 5-Fold CV)", y=1.02, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(ASSETS / "brain_age_progression.png")
    plt.close(fig)


def plot_scatter(lin: dict, neu: dict) -> None:
    m_neu = neu["models"]
    candidates = {
        "Ensembled Brain-Hydra": m_neu["ensemble_hydra"],
        "Ridge Spectral+FC": lin["models"]["ridge_ts_hp_plus_fc"],
    }
    if "hybrid_ridge_hydra" in m_neu:
        candidates["Hybrid (Ridge + Brain-Hydra)"] = m_neu["hybrid_ridge_hydra"]

    best_label = min(candidates.keys(), key=lambda k: candidates[k]["subject"]["mae"])
    best_m = candidates[best_label]
    sub_tbl = pd.DataFrame(best_m["oof_subject_table"])
    x = sub_tbl["age"].to_numpy()
    y = sub_tbl["pred"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    lo, hi = 12.0, 78.0
    ax.plot([lo, hi], [lo, hi], "--", color="#7f8c8d", linewidth=1.4, label="Identity (y = x)")

    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(15, 74, 100)
    ax.plot(xs, slope * xs + intercept, "-", color="#8e44ad", linewidth=2.0, alpha=0.85, label="Linear Fit")

    ax.scatter(x, y, s=75, color="#8e44ad", edgecolors="black", linewidth=0.8, alpha=0.88, zorder=3, label="Subjects (N=49)")
    s = best_m["subject"]
    rel = best_m["reliability"]
    txt = (
        f"{best_label}\n"
        f"MAE = {s['mae']:.2f} yrs | RMSE = {s['rmse']:.2f} yrs\n"
        f"Pearson r = {s['pearson_r']:.3f} | R² = {s['r2']:.3f}\n"
        f"Day 1↔2 r = {rel['session_r']:.3f} (MAD = {rel['session_mad']:.2f} yr)"
    )
    ax.text(
        0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bdc3c7", alpha=0.92),
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Chronological Age (Bin Midpoint, Years)")
    ax.set_ylabel("Predicted Brain Age (OOF, Years)")
    ax.set_title("Unseen-Subject Brain Age Prediction (ds006545)")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    fig.savefig(ASSETS / "brain_age_scatter.png")
    plt.close(fig)


def plot_dropout_and_scalp(neu: dict) -> None:
    ens_h = neu["models"]["ensemble_hydra"]
    ens_t = neu["models"]["ensemble_transformer"]
    pcts = [0, 20, 40, 60]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    for label, curve, col, marker in [
        ("Ensembled Brain-Hydra", ens_h["dropout_curve"], "#8e44ad", "o"),
        ("Ensembled Param-Matched Transformer", ens_t["dropout_curve"], "#2980b9", "s"),
    ]:
        means = np.array([curve[str(p)]["mae_mean"] for p in pcts])
        stds = np.array([curve[str(p)]["mae_std"] for p in pcts])
        ax1.plot(pcts, means, marker=marker, color=col, linewidth=2.2, markersize=7, label=label)
        ax1.fill_between(pcts, means - stds, means + stds, color=col, alpha=0.14)

    ax1.set_xticks(pcts)
    ax1.set_xticklabels([f"{p}%" for p in pcts])
    ax1.set_xlabel("Whole-Pod Dropout Rate at Test Time (% of 35 Modules Masked)")
    ax1.set_ylabel("Subject-Level MAE (Years, Lower is Better)")
    ax1.set_title("Brain Age Hardware Fault Tolerance (0% → 60% Dropout)")
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(frameon=False, loc="upper left")

    interp = ens_h["interpretability"]
    centroids = np.array(interp["centroids"])
    modules = interp["modules"]
    pod_inc = np.array(interp["pod_mae_increase"])

    x, y = centroids[:, 0], centroids[:, 1]
    vmax = max(float(np.max(pod_inc)), 0.05)
    sc = ax2.scatter(
        x, y, c=pod_inc, cmap="YlOrRd", s=260, edgecolors="black", linewidth=0.9,
        vmin=min(0.0, float(pod_inc.min())), vmax=vmax, zorder=3,
    )
    rad = max(np.max(np.hypot(x, y)) * 1.12, 1.0)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(rad * np.cos(theta), rad * np.sin(theta), color="#7f8c8d", linewidth=1.2, zorder=1)
    ax2.plot([-0.15 * rad, 0.0, 0.15 * rad], [rad * 0.99, rad * 1.10, rad * 0.99], color="#7f8c8d", linewidth=1.2, zorder=1)

    offsets = {
        "M009": (-34, 8),
        "M015": (34, 8),
        "M019": (-38, -2),
        "M025": (36, -4),
        "M027": (0, -24),
    }
    top_idx = np.argsort(pod_inc)[-5:]
    for i in top_idx:
        dx, dy = offsets.get(modules[i], (0, 10))
        ax2.annotate(
            f"{modules[i]}\n(+{pod_inc[i]:.2f} yr)",
            (x[i], y[i]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#bdc3c7", alpha=0.88),
            zorder=4,
        )
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Leave-One-Pod-Out MAE Increase (Years)")
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.set_title("2D Scalp Pod-Importance Map (Brain Age)")

    plt.tight_layout()
    fig.savefig(ASSETS / "brain_age_dropout_and_scalp.png")
    plt.close(fig)


def main() -> None:
    with open(RESULTS / "brain_age_linear.json") as f:
        lin = json.load(f)
    with open(RESULTS / "brain_age_results.json") as f:
        neu = json.load(f)
    plot_progression(lin, neu)
    plot_scatter(lin, neu)
    plot_dropout_and_scalp(neu)
    print("Generated all 3 Brain Age plots in assets/ successfully.")


if __name__ == "__main__":
    main()
