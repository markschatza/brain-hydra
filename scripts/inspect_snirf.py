#!/usr/bin/env python3
"""Inspect a sample .snirf file and aggregate BIDS metadata across all 98 runs."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(os.environ.get("BRAIN_HYDRA_DATA_DIR", str(Path.home() / "datasets" / "ds006545")))


def decode_val(v) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.shape == ():
            return decode_val(v.item())
        if v.size == 1:
            return decode_val(v.flat[0])
    return str(v)


def inspect_sample_snirf(path: Path) -> None:
    print(f"=== Inspecting SNIRF: {path} ===")
    with h5py.File(path, "r") as f:
        print("Top-level keys:", list(f.keys()))
        nirs = f["nirs"]
        print("/nirs keys:", list(nirs.keys()))

        if "probe" in nirs:
            probe = nirs["probe"]
            print("/nirs/probe keys:", list(probe.keys()))
            for k in ["wavelengths", "sourceLabels", "detectorLabels"]:
                if k in probe:
                    arr = probe[k][()]
                    print(f"  probe/{k}: shape={arr.shape}, sample={arr[:6]}")

        data_keys = sorted([k for k in nirs.keys() if k.startswith("data")])
        for dk in data_keys:
            dg = nirs[dk]
            ts = dg["dataTimeSeries"]
            tm = dg["time"]
            print(f"\nGroup /nirs/{dk}:")
            print(f"  dataTimeSeries: shape={ts.shape}, dtype={ts.dtype}, MB={ts.nbytes / 1e6:.2f}")
            print(f"  time: shape={tm.shape}, range=[{tm[0]:.3f}, {tm[-1]:.3f}] s, dt_median={np.median(np.diff(tm[()])):.5f} s")

            ml_keys = sorted(
                [k for k in dg.keys() if k.startswith("measurementList")],
                key=lambda x: int(x.replace("measurementList", "")),
            )
            print(f"  measurementList count: {len(ml_keys)}")
            dtype_counts = Counter()
            dlabel_counts = Counter()
            wlen_counts = Counter()
            for mk in ml_keys:
                mg = dg[mk]
                dt = int(mg["dataType"][()].flat[0]) if "dataType" in mg else -1
                dl = decode_val(mg["dataTypeLabel"][()]) if "dataTypeLabel" in mg else ""
                wi = int(mg["wavelengthIndex"][()].flat[0]) if "wavelengthIndex" in mg else -1
                dtype_counts[dt] += 1
                dlabel_counts[dl] += 1
                wlen_counts[wi] += 1
            print("  dataType counts:", dict(dtype_counts))
            print("  dataTypeLabel counts:", dict(dlabel_counts))
            print("  wavelengthIndex counts:", dict(wlen_counts))

            arr = ts[()]
            nan_cols = np.isnan(arr).any(axis=0).sum()
            zero_var_cols = (np.nanstd(arr, axis=0) == 0).sum()
            print(f"  Columns with any NaN: {nan_cols}/{arr.shape[1]}, zero-std: {zero_var_cols}/{arr.shape[1]}")


def inspect_all_metadata(data_root: Path) -> None:
    print("\n=== Inspecting BIDS metadata across all runs ===")
    participants = pd.read_csv(data_root / "participants.tsv", sep="\t")
    print(f"Participants: {len(participants)}")

    events_files = sorted(data_root.glob("sub-*/ses-*/nirs/*_events.tsv"))
    channels_files = sorted(data_root.glob("sub-*/ses-*/nirs/*_channels.tsv"))
    optodes_files = sorted(data_root.glob("sub-*/ses-*/nirs/*_optodes.tsv"))
    print(f"Found {len(events_files)} events.tsv, {len(channels_files)} channels.tsv, {len(optodes_files)} optodes.tsv")

    trial_counts = Counter()
    all_modules = set()
    sds_list = []
    chan_counts = []
    chan_types = Counter()

    for ef in events_files:
        df = pd.read_csv(ef, sep="\t")
        for tt in df["trial_type"]:
            trial_counts[str(tt)] += 1

    for cf, of in zip(channels_files, optodes_files):
        cdf = pd.read_csv(cf, sep="\t")
        odf = pd.read_csv(of, sep="\t")
        chan_counts.append(len(cdf))
        for t in cdf["type"]:
            chan_types[str(t)] += 1
        mods = {str(n)[:4] for n in odf["name"]}
        all_modules.update(mods)

        coords = odf.set_index("name")[["x", "y", "z"]].to_dict("index")
        sd_pairs = cdf[["source", "detector"]].drop_duplicates()
        for src, det in zip(sd_pairs["source"], sd_pairs["detector"]):
            if src in coords and det in coords:
                p1 = coords[src]
                p2 = coords[det]
                d = np.sqrt((p1["x"] - p2["x"]) ** 2 + (p1["y"] - p2["y"]) ** 2 + (p1["z"] - p2["z"]) ** 2)
                sds_list.append(d)

    sds = np.array(sds_list)
    print("Trial type counts across all runs:", dict(trial_counts))
    print("Channel types across all runs:", dict(chan_types))
    print(f"Channel counts per run: min={min(chan_counts)}, median={np.median(chan_counts)}, max={max(chan_counts)}")
    print(f"Canonical modules union ({len(all_modules)}): {sorted(all_modules)}")
    print(
        f"SDS (mm) distribution across {len(sds)} SD pairs: "
        f"min={sds.min():.2f}, p10={np.percentile(sds, 10):.2f}, p25={np.percentile(sds, 25):.2f}, "
        f"p50={np.percentile(sds, 50):.2f}, p75={np.percentile(sds, 75):.2f}, max={sds.max():.2f}"
    )
    print(f"SDS < 15 mm: {(sds < 15).sum()} ({100 * (sds < 15).mean():.1f}%), SDS >= 15 mm: {(sds >= 15).sum()} ({100 * (sds >= 15).mean():.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    sample = args.data_dir / "sub-0043fc1f/ses-1/nirs/sub-0043fc1f_ses-1_task-audio_nirs.snirf"
    if sample.exists():
        inspect_sample_snirf(sample)
    else:
        print(f"Sample SNIRF not found at {sample}")
    inspect_all_metadata(args.data_dir)


if __name__ == "__main__":
    main()
