"""Full 3.76 Hz multi-depth TD-fNIRS dataset loader from cache/multidepth_runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MultiDepthAudioDataset(Dataset):
    """Loads full 3.76 Hz [-4s, +24s] raw DTOF moment clips with zero time averaging."""

    def __init__(
        self,
        cache_dir: Path,
        meta_path: Path,
        signal_key: str = "ts_filt",
        t_start: float = -4.0,
        t_end: float = 24.0,
        n_frames: int = 106,
    ) -> None:
        super().__init__()
        with open(meta_path) as f:
            meta = json.load(f)

        self.modules: list[str] = meta["modules"]
        self.centroids = torch.tensor(meta["centroids"], dtype=torch.float32)
        self.time_grid = np.linspace(t_start, t_end, n_frames, dtype=np.float32)

        clips: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        meta_rows: list[dict] = []

        for run_info in meta["runs"]:
            npz = np.load(cache_dir / run_info["file"], allow_pickle=True)
            ts = npz[signal_key].astype(np.float32)  # (T_run, 35, 3, 6)
            counts = npz["pod_counts"]               # (35, 3)
            tm = npz["time"].astype(np.float32)
            onsets = npz["events_onset"]
            ttypes = npz["events_trial_type"]

            valid_mask = (counts > 0).astype(np.float32)  # (35, 3)

            # Unsupervised per-run channel standardization (zero cross-subject leakage)
            run_std = np.ones((1, 35, 3, 6), dtype=np.float32)
            active_pd = counts > 0
            if np.any(active_pd):
                sub_ts = ts[:, active_pd, :]  # (T_run, N_active, 6)
                sub_std = np.std(sub_ts, axis=0)
                sub_std = np.where(np.isfinite(sub_std) & (sub_std > 1e-6), sub_std, 1.0)
                run_std[0, active_pd, :] = sub_std.astype(np.float32)
            ts_norm = np.nan_to_num(ts / run_std, nan=0.0)
            ts_norm = np.clip(ts_norm, -6.0, 6.0).astype(np.float32)

            # Pre-flatten spatial dims for fast 1D interpolation onto uniform grid
            t_run = ts_norm.shape[0]
            ts_flat = ts_norm.reshape(t_run, -1)  # (T_run, 630)

            for idx, (onset, tt) in enumerate(zip(onsets, ttypes)):
                tt_str = str(tt)
                if tt_str not in ("Story", "Noise"):
                    continue
                target_t = float(onset) + self.time_grid
                # Vectorized linear interpolation across all 630 channels
                idx_hi = np.searchsorted(tm, target_t, side="right")
                idx_hi = np.clip(idx_hi, 1, t_run - 1)
                idx_lo = idx_hi - 1
                t_lo = tm[idx_lo]
                t_hi = tm[idx_hi]
                w = ((target_t - t_lo) / np.maximum(t_hi - t_lo, 1e-6))[:, None]
                clip_flat = (1.0 - w) * ts_flat[idx_lo] + w * ts_flat[idx_hi]
                clip = clip_flat.reshape(n_frames, 35, 3, 6).astype(np.float32)

                # Subtract each clip's pre-stimulus [-4s, 0s] baseline
                base_mask = self.time_grid < 0.0
                clip = clip - clip[base_mask].mean(axis=0, keepdims=True)
                clip = clip * valid_mask[None, :, :, None]

                clips.append(clip)
                masks.append(valid_mask)
                meta_rows.append(
                    {
                        "participant_id": run_info["participant_id"],
                        "session_id": run_info["session_id"],
                        "trial_idx": idx,
                        "trial_type": tt_str,
                        "label": 1.0 if tt_str == "Story" else 0.0,
                    }
                )

        self.clips = torch.from_numpy(np.stack(clips, axis=0))       # (N, 106, 35, 3, 6)
        self.masks = torch.from_numpy(np.stack(masks, axis=0))       # (N, 35, 3)
        self.meta_df = pd.DataFrame(meta_rows)
        self.labels = torch.tensor(self.meta_df["label"].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.clips[idx], self.masks[idx], self.labels[idx]


class UnlabeledRunWindowDataset(Dataset):
    """Loads full unlabeled 3.76 Hz runs for strict subject-isolated SSL pretraining."""

    def __init__(
        self,
        cache_dir: Path,
        meta_path: Path,
        allowed_subjects: set[str],
        signal_key: str = "ts_filt",
        window_len: int = 128,
        crops_per_run: int = 12,
        deterministic: bool = False,
    ) -> None:
        super().__init__()
        with open(meta_path) as f:
            meta = json.load(f)

        self.centroids = torch.tensor(meta["centroids"], dtype=torch.float32)
        self.window_len = window_len
        self.crops_per_run = crops_per_run
        self.deterministic = deterministic

        self.runs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.det_windows: list[tuple[torch.Tensor, torch.Tensor]] = []

        for run_info in meta["runs"]:
            if run_info["participant_id"] not in allowed_subjects:
                continue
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

            ts_t = torch.from_numpy(ts_norm)
            vm_t = torch.from_numpy(valid_mask)
            if deterministic:
                t_run = ts_t.shape[0]
                for start in range(0, max(1, t_run - window_len + 1), window_len):
                    if start + window_len <= t_run:
                        win = ts_t[start : start + window_len]
                        win = (win - win.mean(dim=0, keepdim=True)) * vm_t[None, :, :, None]
                        self.det_windows.append((win, vm_t))
            else:
                self.runs.append((ts_t, vm_t))

    def __len__(self) -> int:
        if self.deterministic:
            return len(self.det_windows)
        return len(self.runs) * self.crops_per_run

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deterministic:
            return self.det_windows[idx]
        run_idx = idx // self.crops_per_run
        ts_t, vm_t = self.runs[run_idx]
        t_run = ts_t.shape[0]
        start = int(torch.randint(0, max(1, t_run - self.window_len + 1), (1,)).item())
        win = ts_t[start : start + self.window_len]
        win = (win - win.mean(dim=0, keepdim=True)) * vm_t[None, :, :, None]
        return win, vm_t


class FullRunAudioDataset:
    """Loads all 98 full continuous ~7.5-minute runs for Chunked O(T) Brain-Hydra."""

    def __init__(self, cache_dir: Path, meta_path: Path, signal_key: str = "ts_filt") -> None:
        with open(meta_path) as f:
            meta = json.load(f)

        self.centroids = torch.tensor(meta["centroids"], dtype=torch.float32)
        raw_runs: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []
        raw_flabels: list[torch.Tensor] = []
        self.run_blocks: list[list[tuple[int, int, float]]] = []
        self.run_meta: list[dict] = []
        max_t = 0

        for run_info in meta["runs"]:
            npz = np.load(cache_dir / run_info["file"], allow_pickle=True)
            ts = npz[signal_key].astype(np.float32)
            counts = npz["pod_counts"]
            tm = npz["time"].astype(np.float32)
            onsets = npz["events_onset"]
            durs = npz["events_duration"]
            ttypes = npz["events_trial_type"]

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
            flabels = np.zeros(t_run, dtype=np.int64)  # 0=Silence
            blocks: list[tuple[int, int, float]] = []

            for onset, dur, tt in zip(onsets, durs, ttypes):
                tt_str = str(tt)
                if tt_str not in ("Story", "Noise"):
                    continue
                onset_f = float(onset)
                dur_f = float(dur)
                cls_id = 2 if tt_str == "Story" else 1
                f_mask = (tm >= onset_f) & (tm <= onset_f + dur_f)
                flabels[f_mask] = cls_id

                s_idx = int(np.searchsorted(tm, onset_f, side="left"))
                e_idx = int(np.searchsorted(tm, onset_f + 24.0, side="right"))
                s_idx = max(0, min(s_idx, t_run - 2))
                e_idx = max(s_idx + 2, min(e_idx, t_run))
                blocks.append((s_idx, e_idx, 1.0 if tt_str == "Story" else 0.0))

            raw_runs.append(torch.from_numpy(ts_norm))
            raw_masks.append(torch.from_numpy(valid_mask))
            raw_flabels.append(torch.from_numpy(flabels))
            self.run_blocks.append(blocks)
            self.run_meta.append(
                {
                    "participant_id": run_info["participant_id"],
                    "session_id": run_info["session_id"],
                    "t_run": t_run,
                }
            )

        n_runs = len(raw_runs)
        self.max_t = max_t
        self.runs = torch.zeros((n_runs, max_t, 35, 3, 6), dtype=torch.float32)
        self.masks = torch.stack(raw_masks, dim=0)
        self.frame_labels = torch.full((n_runs, max_t), -100, dtype=torch.long)
        for i, (r, fl) in enumerate(zip(raw_runs, raw_flabels)):
            t_len = r.shape[0]
            self.runs[i, :t_len] = r
            self.frame_labels[i, :t_len] = fl
        self.meta_df = pd.DataFrame(self.run_meta)
