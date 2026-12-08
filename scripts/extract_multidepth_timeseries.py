#!/usr/bin/env python3
"""Extract full 3.76 Hz Multi-Depth Pod time series from ds006545 .snirf files."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.environ.get("BRAIN_HYDRA_DATA_DIR", str(Path.home() / "datasets" / "ds006545")))
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"

MOMENT_ORDER = [
    ("690.0", "sum"),
    ("690.0", "mean"),
    ("690.0", "variance"),
    ("905.0", "sum"),
    ("905.0", "mean"),
    ("905.0", "variance"),
]

DEPTH_BINS = [
    ("short", 0.0, 15.0),
    ("medium", 15.0, 28.0),
    ("long", 28.0, 1e6),
]


def compute_canonical_modules(data_root: Path) -> tuple[list[str], np.ndarray]:
    """Compute sorted union of module IDs and their mean 3D coordinates (mm)."""
    mod_coords: dict[str, list[np.ndarray]] = {}
    for opt_path in sorted(data_root.glob("sub-*/ses-*/nirs/*_optodes.tsv")):
        df = pd.read_csv(opt_path, sep="\t")
        df["mod"] = df["name"].astype(str).str[:4]
        grouped = df.groupby("mod")[["x", "y", "z"]].mean()
        for mod, row in grouped.iterrows():
            mod_coords.setdefault(str(mod), []).append(row.to_numpy(dtype=np.float64))
    modules = sorted(mod_coords.keys())
    centroids = np.stack([np.mean(mod_coords[m], axis=0) for m in modules], axis=0)
    return modules, centroids


def process_one_run(
    snirf_path_str: str,
    modules: list[str],
    mod_centroids: np.ndarray,
) -> dict:
    """Process one .snirf run into (T, 35, 3, 6) multi-depth pod time series."""
    snirf_path = Path(snirf_path_str)
    stem = snirf_path.name.replace("_nirs.snirf", "")
    nirs_dir = snirf_path.parent
    sub_id = snirf_path.parents[2].name
    ses_id = snirf_path.parents[1].name

    channels_df = pd.read_csv(nirs_dir / f"{stem}_channels.tsv", sep="\t")
    optodes_df = pd.read_csv(nirs_dir / f"{sub_id}_{ses_id}_optodes.tsv", sep="\t")
    events_df = pd.read_csv(nirs_dir / f"{stem}_events.tsv", sep="\t")

    with h5py.File(snirf_path, "r") as f:
        ts = f["nirs/data1/dataTimeSeries"][()]
        tm = f["nirs/data1/time"][()].astype(np.float64)

    if ts.shape[1] != len(channels_df):
        raise ValueError(f"{snirf_path}: ts cols {ts.shape[1]} != channels.tsv rows {len(channels_df)}")

    col_map: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
    for idx, row in enumerate(channels_df.itertuples(index=False)):
        parts = str(row.name).split("-")
        wl = parts[2]
        mom = parts[3]
        key = (str(row.source), str(row.detector))
        col_map.setdefault(key, {})[(wl, mom)] = idx

    opt_coords = optodes_df.set_index("name")[["x", "y", "z"]].to_dict("index")

    col_indices = []
    sds_list = []
    midpoints = []
    for (src, det), mdict in col_map.items():
        if len(mdict) != 6 or src not in opt_coords or det not in opt_coords:
            continue
        idxs = [mdict[m] for m in MOMENT_ORDER]
        sub_ts = ts[:, idxs]
        if not np.all(np.isfinite(sub_ts)):
            continue
        s690 = sub_ts[:, 0]
        s905 = sub_ts[:, 3]
        if np.min(s690) <= 0 or np.min(s905) <= 0 or np.std(s690) == 0 or np.std(s905) == 0:
            continue
        p1 = opt_coords[src]
        p2 = opt_coords[det]
        v1 = np.array([p1["x"], p1["y"], p1["z"]], dtype=np.float64)
        v2 = np.array([p2["x"], p2["y"], p2["z"]], dtype=np.float64)
        d = float(np.linalg.norm(v1 - v2))
        col_indices.append(idxs)
        sds_list.append(d)
        midpoints.append(0.5 * (v1 + v2))

    col_idx_arr = np.asarray(col_indices, dtype=np.int64)
    sds = np.asarray(sds_list, dtype=np.float64)
    mids = np.asarray(midpoints, dtype=np.float64)

    raw_moments = ts[:, col_idx_arr]  # (T, N_sd, 6)
    fs = 1.0 / float(np.median(np.diff(tm)))
    sos_bp = signal.butter(4, [0.01, 0.20], btype="bandpass", fs=fs, output="sos")
    sos_hp = signal.butter(4, 0.01, btype="highpass", fs=fs, output="sos")

    t_len, n_sd, n_mom = raw_moments.shape
    bp_moments = np.empty((t_len, n_sd, n_mom), dtype=np.float32)
    hp_moments = np.empty((t_len, n_sd, n_mom), dtype=np.float32)

    for k, (_, mom_name) in enumerate(MOMENT_ORDER):
        arr = raw_moments[:, :, k]
        med = np.median(arr, axis=0, keepdims=True)
        delta = -np.log(arr / med) if mom_name == "sum" else (arr - med)
        bp_moments[:, :, k] = signal.sosfiltfilt(sos_bp, delta, axis=0).astype(np.float32)
        hp_moments[:, :, k] = signal.sosfiltfilt(sos_hp, delta, axis=0).astype(np.float32)

    # Assign each SD pair to nearest canonical pod centroid and depth bin
    dists = np.linalg.norm(mids[:, None, :] - mod_centroids[None, :, :], axis=-1)
    pod_assign = np.argmin(dists, axis=1)  # (N_sd,)

    depth_assign = np.full(n_sd, -1, dtype=np.int64)
    for b_idx, (_, lo, hi) in enumerate(DEPTH_BINS):
        depth_assign[(sds >= lo) & (sds < hi)] = b_idx

    n_pods = len(modules)
    n_bins = len(DEPTH_BINS)
    ts_filt = np.full((t_len, n_pods, n_bins, n_mom), np.nan, dtype=np.float32)
    ts_hp = np.full((t_len, n_pods, n_bins, n_mom), np.nan, dtype=np.float32)
    pod_counts = np.zeros((n_pods, n_bins), dtype=np.int16)

    for p in range(n_pods):
        p_mask = pod_assign == p
        if not np.any(p_mask):
            continue
        for b in range(n_bins):
            mask = p_mask & (depth_assign == b)
            cnt = int(np.sum(mask))
            pod_counts[p, b] = cnt
            if cnt > 0:
                ts_filt[:, p, b, :] = np.mean(bp_moments[:, mask, :], axis=1, dtype=np.float64).astype(np.float32)
                ts_hp[:, p, b, :] = np.mean(hp_moments[:, mask, :], axis=1, dtype=np.float64).astype(np.float32)

    out_path = CACHE_DIR / f"{sub_id}_{ses_id}.npz"
    np.savez_compressed(
        out_path,
        ts_filt=ts_filt,
        ts_hp=ts_hp,
        pod_counts=pod_counts,
        time=tm.astype(np.float32),
        events_onset=events_df["onset"].to_numpy(dtype=np.float32),
        events_duration=events_df["duration"].to_numpy(dtype=np.float32),
        events_trial_type=events_df["trial_type"].astype(str).to_numpy(),
    )

    return {
        "participant_id": sub_id,
        "session_id": ses_id,
        "file": out_path.name,
        "T": int(t_len),
        "fs": float(fs),
        "n_valid_sd": int(n_sd),
        "active_pods_short": int((pod_counts[:, 0] > 0).sum()),
        "active_pods_medium": int((pod_counts[:, 1] > 0).sum()),
        "active_pods_long": int((pod_counts[:, 2] > 0).sum()),
        "file_mb": float(out_path.stat().st_size / (1024 * 1024)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    modules, centroids = compute_canonical_modules(args.data_dir)
    snirf_files = sorted(args.data_dir.glob("sub-*/ses-*/nirs/*_task-audio_nirs.snirf"))
    print(f"Extracting multi-depth time series for {len(snirf_files)} runs across {len(modules)} pods...")

    run_infos = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_one_run, str(p), modules, centroids): p for p in snirf_files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching runs"):
            run_infos.append(fut.result())

    run_infos.sort(key=lambda r: (r["participant_id"], r["session_id"]))
    total_mb = sum(r["file_mb"] for r in run_infos)

    meta = {
        "modules": modules,
        "centroids": centroids.tolist(),
        "depth_bins": [{"name": n, "min_mm": lo, "max_mm": hi} for n, lo, hi in DEPTH_BINS],
        "moments": [f"{wl}-{mom}" for wl, mom in MOMENT_ORDER],
        "runs": run_infos,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"Cached {len(run_infos)} runs ({total_mb:.1f} MB total) in {dt:.1f} s -> {CACHE_DIR}")
    for b_name, key in [("short (<15mm)", "active_pods_short"), ("medium (15-28mm)", "active_pods_medium"), ("long (>=28mm)", "active_pods_long")]:
        vals = [r[key] for r in run_infos]
        print(f"  Active pods {b_name:18s}: mean={np.mean(vals):.1f}/35, min={np.min(vals)}/35, max={np.max(vals)}/35")


if __name__ == "__main__":
    main()
