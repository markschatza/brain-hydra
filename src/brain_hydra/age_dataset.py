"""Brain Age dataset, age-stratified 5-fold splits, and optical/spectral feature extraction."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_PARTICIPANTS_TSV = Path(
    os.environ.get("BRAIN_HYDRA_DATA_DIR", str(Path.home() / "datasets" / "ds006545"))
) / "participants.tsv"


def parse_age_midpoint(age_str: str) -> float:
    """Convert 5-year BIDS age bin string (e.g. '35-39') to numeric midpoint in years."""
    s = str(age_str).strip()
    if "-" in s:
        lo, hi = s.split("-", 1)
        return 0.5 * (float(lo) + float(hi))
    return float(s)


def load_participant_ages(participants_tsv: Path = DEFAULT_PARTICIPANTS_TSV) -> dict[str, float]:
    """Load participant_id -> numeric age midpoint (years) from participants.tsv."""
    df = pd.read_csv(participants_tsv, sep="\t")
    return {
        str(row["participant_id"]): parse_age_midpoint(str(row["age"]))
        for _, row in df.iterrows()
    }


def make_age_stratified_folds(ages: dict[str, float], n_splits: int = 5) -> dict[str, int]:
    """Deterministic snake-ordered age-stratified subject folds (zero subject leakage)."""
    ordered = sorted(ages.items(), key=lambda kv: (kv[1], kv[0]))
    folds: dict[str, int] = {}
    for idx, (pid, _) in enumerate(ordered):
        cycle = idx // n_splits
        rem = idx % n_splits
        fold = rem if (cycle % 2 == 0) else (n_splits - 1 - rem)
        folds[pid] = fold
    return folds


def extract_run_age_features(ts: np.ndarray, counts: np.ndarray, fs: float = 3.76) -> dict[str, np.ndarray]:
    """Extract optical amplitude, spectral bandpower, depth-gradient, and FC features for one run."""
    T, P, D, M = ts.shape
    active_pd = counts > 0  # (35, 3)

    # 1. Log-RMS optical amplitude per (pod, depth, moment): 630 dims (NaN where dead)
    log_rms = np.full((P, D, M), np.nan, dtype=np.float32)
    if np.any(active_pd):
        sub_ts = ts[:, active_pd, :]
        rms = np.sqrt(np.mean(np.square(sub_ts), axis=0))
        log_rms[active_pd, :] = np.log(np.maximum(rms, 1e-8)).astype(np.float32)

    # 2. Relative spectral bandpower on active channels (4 physiological bands)
    bands = [(0.01, 0.08), (0.08, 0.20), (0.20, 0.50), (0.50, 1.50)]
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    bandpower = np.full((P, D, M, len(bands)), np.nan, dtype=np.float32)
    if np.any(active_pd):
        sub_ts = ts[:, active_pd, :]
        sub_std = np.std(sub_ts, axis=0, keepdims=True)
        sub_norm = (sub_ts - np.mean(sub_ts, axis=0, keepdims=True)) / np.where(sub_std > 1e-6, sub_std, 1.0)
        psd = np.square(np.abs(np.fft.rfft(sub_norm, axis=0)))  # (F, N_act, 6)
        tot_pow = np.sum(psd[(freqs >= 0.01) & (freqs <= 1.50)], axis=0) + 1e-8
        for bi, (f_lo, f_hi) in enumerate(bands):
            b_mask = (freqs >= f_lo) & (freqs < f_hi)
            bp = np.sum(psd[b_mask], axis=0) / tot_pow
            bandpower[active_pd, :, bi] = bp.astype(np.float32)

    # 3. Deep-to-shallow optical gradient (depth 2 - depth 0 log-RMS) + lag-1 autocorr per (pod, moment)
    depth_grad = log_rms[:, 2, :] - log_rms[:, 0, :]  # (35, 6), NaN if either dead
    lag1_ac = np.full((P, D, M), np.nan, dtype=np.float32)
    if np.any(active_pd):
        x0 = ts[:-1, active_pd, :]
        x1 = ts[1:, active_pd, :]
        x0c = x0 - np.mean(x0, axis=0, keepdims=True)
        x1c = x1 - np.mean(x1, axis=0, keepdims=True)
        denom = np.sqrt(np.sum(x0c ** 2, axis=0) * np.sum(x1c ** 2, axis=0)) + 1e-8
        lag1_ac[active_pd, :] = (np.sum(x0c * x1c, axis=0) / denom).astype(np.float32)

    # Aggregate bandpower across active depths per (pod, moment) to keep dim compact (35*6*4 = 840)
    bp_pod = np.nanmean(bandpower, axis=1)  # (35, 6, 4)
    ac_pod = np.nanmean(lag1_ac, axis=1)    # (35, 6)

    # 4. Pod-to-pod functional connectivity summary (deepest active depth, mean-DTOF 690 & 905 nm: moments 1, 4)
    fc_vecs = []
    for m_idx in (1, 4):
        pod_sig = np.full((T, P), np.nan, dtype=np.float32)
        for p in range(P):
            # Prefer deep (>=28mm), fallback mid (15-28mm)
            d_sel = 2 if counts[p, 2] > 0 else (1 if counts[p, 1] > 0 else -1)
            if d_sel >= 0:
                s = ts[:, p, d_sel, m_idx]
                sd = np.std(s)
                if sd > 1e-6:
                    pod_sig[:, p] = (s - np.mean(s)) / sd
        # Correlation matrix across pods
        valid_p = np.isfinite(pod_sig[0])
        node_strength = np.full(P, np.nan, dtype=np.float32)
        if np.sum(valid_p) > 2:
            sub = pod_sig[:, valid_p]
            corr = (sub.T @ sub) / float(T)
            np.fill_diagonal(corr, 0.0)
            ns = np.mean(np.abs(corr), axis=1)
            node_strength[valid_p] = ns.astype(np.float32)
        fc_vecs.append(node_strength)

    spectral_feats = np.concatenate(
        [
            log_rms.reshape(-1),   # 630
            bp_pod.reshape(-1),    # 840
            depth_grad.reshape(-1),  # 210
            ac_pod.reshape(-1),    # 210
        ]
    ).astype(np.float32)
    fc_feats = np.concatenate(fc_vecs).astype(np.float32)  # 70
    return {"spectral": spectral_feats, "fc": fc_feats}


class BrainAgeRunDataset:
    """Loads all 98 full 3.76 Hz runs for Brain Age regression & classification."""

    def __init__(
        self,
        cache_dir: Path,
        meta_path: Path,
        participants_tsv: Path = DEFAULT_PARTICIPANTS_TSV,
        signal_key: str = "ts_hp",
    ) -> None:
        with open(meta_path) as f:
            meta = json.load(f)

        self.ages_map = load_participant_ages(participants_tsv)
        self.centroids = torch.tensor(meta["centroids"], dtype=torch.float32)

        raw_runs: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []
        run_meta: list[dict] = []
        max_t = 0

        for run_info in meta["runs"]:
            pid = run_info["participant_id"]
            age = float(self.ages_map[pid])
            npz = np.load(cache_dir / run_info["file"], allow_pickle=True)
            ts = npz[signal_key].astype(np.float32)
            counts = npz["pod_counts"]
            valid_mask = (counts > 0).astype(np.float32)

            run_std = np.ones((1, 35, 3, 6), dtype=np.float32)
            active_pd = counts > 0
            if np.any(active_pd):
                sub_ts = ts[:, active_pd, :]
                sub_std = np.std(sub_ts, axis=0)
                sub_std = np.where(np.isfinite(sub_std) & (sub_std > 1e-6), sub_std, 1.0)
                run_std[0, active_pd, :] = sub_std.astype(np.float32)
            ts_norm = np.nan_to_num(ts / run_std, nan=0.0)
            ts_norm = np.clip(ts_norm, -6.0, 6.0).astype(np.float32)

            t_run = ts_norm.shape[0]
            max_t = max(max_t, t_run)
            raw_runs.append(torch.from_numpy(ts_norm))
            raw_masks.append(torch.from_numpy(valid_mask))
            run_meta.append(
                {
                    "participant_id": pid,
                    "session_id": run_info["session_id"],
                    "age": age,
                    "age_group": 1.0 if age >= 45.0 else 0.0,
                    "t_run": t_run,
                }
            )

        n_runs = len(raw_runs)
        self.max_t = max_t
        self.runs = torch.zeros((n_runs, max_t, 35, 3, 6), dtype=torch.float32)
        self.masks = torch.stack(raw_masks, dim=0)
        self.t_runs = np.array([m["t_run"] for m in run_meta], dtype=np.int64)
        for i, r in enumerate(raw_runs):
            self.runs[i, : r.shape[0]] = r

        self.meta_df = pd.DataFrame(run_meta)
        self.ages = torch.tensor(self.meta_df["age"].to_numpy(), dtype=torch.float32)
