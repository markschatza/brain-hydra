#!/usr/bin/env python3
"""Extract pod-level HRF-lagged block features from ds006545 .snirf files."""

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
CACHE_DIR = ROOT / "cache"

# Prahl molar extinction coefficients (log10, cm^-1 M^-1)
E_HBO_690, E_HBR_690 = 276.0, 2052.0
E_HBO_905, E_HBR_905 = 1214.0, 758.0
DPF_690, DPF_905 = 6.0, 5.0
EXT_MAT = np.array([[E_HBO_690, E_HBR_690], [E_HBO_905, E_HBR_905]], dtype=np.float64)
EXT_INV = np.linalg.inv(EXT_MAT)

MOMENT_ORDER = [
    ("690.0", "sum"),
    ("690.0", "mean"),
    ("690.0", "variance"),
    ("905.0", "sum"),
    ("905.0", "mean"),
    ("905.0", "variance"),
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


def regress_out_short(long_ts: np.ndarray, short_mean: np.ndarray) -> np.ndarray:
    """Regress global short-channel mean time series out of each long channel via OLS."""
    s = short_mean - np.mean(short_mean)
    denom = float(np.dot(s, s))
    if denom < 1e-18:
        return long_ts
    beta = (s @ long_ts) / denom
    return long_ts - np.outer(s, beta)


def process_one_run(
    snirf_path_str: str,
    modules: list[str],
    mod_centroids: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    """Process one .snirf run into pod-level HRF-lagged block features."""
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
        tm = f["nirs/data1/time"][()]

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

    short_mask = sds < 15.0
    long_mask = sds >= 15.0
    if long_mask.sum() == 0:
        raise ValueError(f"{snirf_path}: 0 valid long-separation channels")

    raw_moments = ts[:, col_idx_arr]
    fs = 1.0 / float(np.median(np.diff(tm)))
    sos = signal.butter(4, [0.01, 0.20], btype="bandpass", fs=fs, output="sos")

    filt_moments = np.empty_like(raw_moments, dtype=np.float64)
    for k, (_, mom_name) in enumerate(MOMENT_ORDER):
        arr = raw_moments[:, :, k]
        med = np.median(arr, axis=0, keepdims=True)
        delta = -np.log(arr / med) if mom_name == "sum" else (arr - med)
        filt_moments[:, :, k] = signal.sosfiltfilt(sos, delta, axis=0)

    dod_690 = filt_moments[:, :, 0]
    dod_905 = filt_moments[:, :, 3]
    l_690 = (sds / 10.0) * DPF_690
    l_905 = (sds / 10.0) * DPF_905
    dmu_690 = dod_690 / (np.log(10.0) * l_690[None, :])
    dmu_905 = dod_905 / (np.log(10.0) * l_905[None, :])
    dmu = np.stack([dmu_690, dmu_905], axis=-1)
    hb = np.einsum("ij,tnj->tni", EXT_INV, dmu) * 1e6

    hb_long = hb[:, long_mask, :]
    mom_long = filt_moments[:, long_mask, :]
    mids_long = mids[long_mask]

    if short_mask.sum() > 0:
        hb_short_mean = np.mean(hb[:, short_mask, :], axis=1)
        mom_short_mean = np.mean(filt_moments[:, short_mask, :], axis=1)
        hb_long_scr = np.stack(
            [regress_out_short(hb_long[:, :, j], hb_short_mean[:, j]) for j in range(2)],
            axis=-1,
        )
        mom_long_scr = np.stack(
            [regress_out_short(mom_long[:, :, j], mom_short_mean[:, j]) for j in range(6)],
            axis=-1,
        )
    else:
        hb_long_scr = hb_long.copy()
        mom_long_scr = mom_long.copy()

    dists = np.linalg.norm(mids_long[:, None, :] - mod_centroids[None, :, :], axis=-1)
    pod_assign = np.argmin(dists, axis=1)

    n_pods = len(modules)
    t_len = tm.shape[0]

    def aggregate_pods(arr: np.ndarray) -> np.ndarray:
        n_feat = arr.shape[2]
        out = np.full((t_len, n_pods, n_feat), np.nan, dtype=np.float32)
        for p in range(n_pods):
            mask = pod_assign == p
            if np.any(mask):
                out[:, p, :] = np.mean(arr[:, mask, :], axis=1, dtype=np.float64).astype(np.float32)
        return out

    pod_hb = aggregate_pods(hb_long)
    pod_hb_scr = aggregate_pods(hb_long_scr)
    pod_mom = aggregate_pods(mom_long)
    pod_mom_scr = aggregate_pods(mom_long_scr)

    block_feats: dict[str, list[np.ndarray]] = {"hb": [], "hb_scr": [], "mom": [], "mom_scr": []}
    block_meta: list[dict] = []

    for trial_idx, ev in enumerate(events_df.itertuples(index=False)):
        onset = float(ev.onset)
        dur = float(ev.duration)
        tt = str(ev.trial_type)

        base_mask = (tm >= max(float(tm[0]), onset - 4.0)) & (tm < onset)
        if tt in ("Story", "Noise"):
            act_mask = (tm >= onset + 5.0) & (tm <= onset + min(dur, 20.0))
        else:
            act_mask = (tm >= onset + 4.0) & (tm <= onset + min(dur, 9.0))

        if not np.any(base_mask) or not np.any(act_mask):
            continue

        for key, arr in [("hb", pod_hb), ("hb_scr", pod_hb_scr), ("mom", pod_mom), ("mom_scr", pod_mom_scr)]:
            act_mean = np.mean(arr[act_mask], axis=0)
            base_mean = np.mean(arr[base_mask], axis=0)
            block_feats[key].append((act_mean - base_mean).astype(np.float32))

        block_meta.append(
            {
                "participant_id": sub_id,
                "session_id": ses_id,
                "trial_idx": trial_idx,
                "trial_type": tt,
                "onset": onset,
                "duration": dur,
            }
        )

    run_arrays = {k: np.stack(v, axis=0) for k, v in block_feats.items()}
    run_info = {
        "participant_id": sub_id,
        "session_id": ses_id,
        "n_total_sd": len(col_map),
        "n_valid_sd": len(sds),
        "n_short": int(short_mask.sum()),
        "n_long": int(long_mask.sum()),
        "n_active_pods": int(len(np.unique(pod_assign))),
        "n_blocks": len(block_meta),
    }
    return run_info, run_arrays, block_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    modules, centroids = compute_canonical_modules(args.data_dir)
    print(f"Canonical modules ({len(modules)}): {modules}")

    snirf_files = sorted(args.data_dir.glob("sub-*/ses-*/nirs/*_task-audio_nirs.snirf"))
    print(f"Found {len(snirf_files)} .snirf runs. Extracting features...")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_one_run, str(p), modules, centroids): p for p in snirf_files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting runs"):
            results.append(fut.result())

    results.sort(key=lambda x: (x[0]["participant_id"], x[0]["session_id"]))

    run_infos = [r[0] for r in results]
    all_meta = [m for r in results for m in r[2]]
    hb = np.concatenate([r[1]["hb"] for r in results], axis=0)
    hb_scr = np.concatenate([r[1]["hb_scr"] for r in results], axis=0)
    mom = np.concatenate([r[1]["mom"] for r in results], axis=0)
    mom_scr = np.concatenate([r[1]["mom_scr"] for r in results], axis=0)

    meta_df = pd.DataFrame(all_meta)
    meta_df.to_csv(CACHE_DIR / "blocks_meta.csv", index=False)
    np.savez_compressed(
        CACHE_DIR / "pod_blocks.npz",
        hb=hb,
        hb_scr=hb_scr,
        mom=mom,
        mom_scr=mom_scr,
        modules=np.array(modules),
        centroids=centroids,
    )
    with open(CACHE_DIR / "run_summary.json", "w") as f:
        json.dump(run_infos, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"Cached {len(meta_df)} blocks across {len(run_infos)} runs in {dt:.1f} s.")
    print(f"Shapes: hb={hb.shape}, mom={mom.shape}")
    valid_rates = [r["n_valid_sd"] / max(r["n_total_sd"], 1) for r in run_infos]
    active_pods = [r["n_active_pods"] for r in run_infos]
    print(
        f"Valid SD rate: mean={100 * np.mean(valid_rates):.1f}%, min={100 * np.min(valid_rates):.1f}%; "
        f"Active pods/run: mean={np.mean(active_pods):.1f}/{len(modules)}, min={np.min(active_pods)}"
    )


if __name__ == "__main__":
    main()
