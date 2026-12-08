#!/usr/bin/env python3
"""Generate a clean, minimalist single-panel README hero figure for brain-hydra.

Reads real measured metrics from ``results/ablation_hydra_vs_transformer.json``
(preferred when available) or ``results/hydra_results.json``, alongside verified
linear baseline anchors (or ``results/logreg_baseline.json`` if present).
Outputs ``assets/hero.png`` at 300 DPI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEFAULT_OUT = ROOT / "assets" / "hero.png"

PALETTE = {
    "mbll": "#94A3B8",        # Light slate
    "dtof": "#3B82F6",        # Steel blue
    "transformer": "#D97706", # Muted amber
    "hydra": "#0F766E",       # Hero teal
    "ink": "#0F172A",
    "muted": "#64748B",
    "grid": "#E5E7EB",
}

# Verified Model 1 linear baseline anchors (from ds006545 5-fold subject-grouped CV)
LINEAR_ANCHORS = {
    "mbll": {"mean": 0.5913, "std": 0.0142},
    "dtof": {"mean": 0.7145, "std": 0.0186},
}


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.labelcolor": PALETTE["ink"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def extract_headline_data() -> dict[str, Any]:
    """Assemble real measured metrics from results/ JSONs."""
    baseline = load_json_if_exists(RESULTS_DIR / "logreg_baseline.json")
    if baseline is not None:
        b = baseline["binary_story_vs_noise"]
        mbll = {"mean": b["HbO+HbR (MBLL)"]["fold_auc_mean"], "std": b["HbO+HbR (MBLL)"]["fold_auc_std"]}
        dtof = {"mean": b["DTOF Moments (all 6)"]["fold_auc_mean"], "std": b["DTOF Moments (all 6)"]["fold_auc_std"]}
    else:
        mbll = LINEAR_ANCHORS["mbll"]
        dtof = LINEAR_ANCHORS["dtof"]

    ablation = load_json_if_exists(RESULTS_DIR / "ablation_hydra_vs_transformer.json")
    if ablation is not None:
        h = ablation["hydra"]
        t = ablation["transformer"]
        return {
            "mbll": mbll,
            "dtof": dtof,
            "hydra": {"mean": h["fold_auc_mean"], "std": h["fold_auc_std"]},
            "transformer": {"mean": t["fold_auc_mean"], "std": t["fold_auc_std"]},
        }

    hydra_res = load_json_if_exists(RESULTS_DIR / "hydra_results.json")
    if hydra_res is None:
        raise FileNotFoundError(
            f"Neither {RESULTS_DIR / 'ablation_hydra_vs_transformer.json'} nor "
            f"{RESULTS_DIR / 'hydra_results.json'} found."
        )
    h = hydra_res["brain_hydra_ts_filt"]
    return {
        "mbll": mbll,
        "dtof": dtof,
        "hydra": {"mean": h["fold_auc_mean"], "std": h["fold_auc_std"]},
        "transformer": None,
    }


def plot_hero(out_path: Path) -> Path:
    configure_style()
    data = extract_headline_data()

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.85, bottom=0.18)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.6, color=PALETTE["grid"])

    rows = [
        ("MBLL HbO+HbR\n(Linear)", data["mbll"], PALETTE["mbll"]),
        ("DTOF Moments\n(Linear, all 6)", data["dtof"], PALETTE["dtof"]),
        ("Brain-Transformer\n(4L, matched)", data["transformer"], PALETTE["transformer"]),
        ("Brain-Hydra\n(4L Mamba-2)", data["hydra"], PALETTE["hydra"]),
    ]

    y_pos = np.arange(len(rows))
    for i, (_, vals, color) in enumerate(rows):
        if vals is None:
            ax.text(
                0.515,
                y_pos[i],
                "running…",
                va="center",
                ha="left",
                fontsize=8.8,
                style="italic",
                color=PALETTE["muted"],
            )
            continue
        ax.barh(
            y_pos[i],
            vals["mean"],
            height=0.52,
            color=color,
            alpha=0.92,
            zorder=3,
        )
        ax.errorbar(
            vals["mean"],
            y_pos[i],
            xerr=vals["std"],
            fmt="none",
            ecolor="#334155",
            elinewidth=1.0,
            capsize=2.6,
            zorder=4,
        )
        ax.text(
            vals["mean"] + vals["std"] + 0.008,
            y_pos[i],
            f"{vals['mean']:.3f}",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold" if color == PALETTE["hydra"] else "normal",
            color=PALETTE["ink"],
        )

    ax.axvline(0.50, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(0.504, -0.44, "Chance", fontsize=7.6, color=PALETTE["muted"], va="center", ha="left")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_xlim(0.48, 0.83)
    ax.set_ylim(-0.58, len(rows) - 0.42)
    ax.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax.set_xlabel("5-Fold ROC-AUC (±1 SD)")
    ax.set_title("Story vs. Noise Decoding (ds006545)", loc="left", pad=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate minimalist brain-hydra README hero figure.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    args = parser.parse_args()
    saved = plot_hero(args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
