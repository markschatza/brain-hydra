#!/usr/bin/env python3
"""Download OpenNeuro ds006545 directly from its public AWS S3 bucket."""

from __future__ import annotations

import argparse
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
from tqdm import tqdm

BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds006545/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SAMPLE_SNIRF = "ds006545/sub-0043fc1f/ses-1/nirs/sub-0043fc1f_ses-1_task-audio_nirs.snirf"
DEFAULT_DATA_DIR = Path(os.environ.get("BRAIN_HYDRA_DATA_DIR", str(Path.home() / "datasets" / "ds006545")))


def list_s3_files(prefix: str = PREFIX) -> list[tuple[str, int]]:
    """Return all (key, size_bytes) entries under the S3 prefix."""
    token = None
    files: list[tuple[str, int]] = []
    while True:
        url = f"{BUCKET_URL}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
        root = ET.fromstring(data)
        for content in root.findall("s3:Contents", S3_NS):
            key = content.find("s3:Key", S3_NS).text
            size = int(content.find("s3:Size", S3_NS).text)
            if not key.endswith("/"):
                files.append((key, size))
        trunc = root.find("s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", S3_NS).text
        else:
            break
    return files


def download_one(key: str, expected_size: int, out_root: Path, chunk_size: int = 1024 * 1024) -> tuple[str, int, bool]:
    """Download one S3 object atomically via .part file. Returns (key, bytes_downloaded, skipped)."""
    rel = key[len(PREFIX):] if key.startswith(PREFIX) else key
    dest = out_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_size:
        return key, 0, True

    part = dest.with_suffix(dest.suffix + ".part")
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    downloaded = 0
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
            if part.stat().st_size != expected_size:
                raise IOError(f"Size mismatch for {key}: got {part.stat().st_size}, expected {expected_size}")
            part.replace(dest)
            return key, downloaded, False
        except Exception:
            if part.exists():
                part.unlink()
            if attempt == 3:
                raise
            downloaded = 0
            time.sleep(1.5 * (attempt + 1))
    return key, downloaded, False


def verify_snirfs(snirf_keys: list[tuple[str, int]], out_root: Path) -> None:
    """Verify all downloaded .snirf files match expected size and open cleanly as HDF5."""
    errors = []
    for key, expected_size in tqdm(snirf_keys, desc="Verifying HDF5"):
        rel = key[len(PREFIX):] if key.startswith(PREFIX) else key
        path = out_root / rel
        if not path.exists() or path.stat().st_size != expected_size:
            errors.append(f"Missing or wrong size: {path}")
            continue
        try:
            with h5py.File(path, "r") as f:
                if "nirs" not in f:
                    errors.append(f"Missing /nirs group in {path}")
        except Exception as exc:
            errors.append(f"Corrupt HDF5 {path}: {exc}")
    if errors:
        raise RuntimeError("SNIRF verification failed:\n" + "\n".join(errors[:10]))
    print(f"Verified {len(snirf_keys)} / {len(snirf_keys)} .snirf files successfully.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mode", choices=["metadata", "sample", "full", "verify"], default="metadata")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    all_files = list_s3_files()
    non_snirf = [(k, s) for k, s in all_files if not k.endswith(".snirf")]
    snirfs = [(k, s) for k, s in all_files if k.endswith(".snirf")]
    print(f"S3 listing: {len(all_files)} total files ({len(non_snirf)} metadata, {len(snirfs)} .snirf)")

    if args.mode == "metadata":
        targets = non_snirf
    elif args.mode == "sample":
        targets = [item for item in snirfs if item[0] == SAMPLE_SNIRF]
        if not targets:
            raise RuntimeError(f"Sample file {SAMPLE_SNIRF} not found on S3.")
    elif args.mode == "full":
        targets = all_files
    elif args.mode == "verify":
        verify_snirfs(snirfs, args.data_dir)
        return

    t0 = time.perf_counter()
    total_bytes = 0
    skipped_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, k, s, args.data_dir) for k, s in targets]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Downloading ({args.mode})"):
            _, nbytes, skipped = fut.result()
            total_bytes += nbytes
            if skipped:
                skipped_count += 1
    dt = max(time.perf_counter() - t0, 1e-6)
    mb = total_bytes / (1024 * 1024)
    print(
        f"Done ({args.mode}): downloaded {mb:.2f} MB in {dt:.2f} s "
        f"({mb / dt:.2f} MB/s), skipped {skipped_count}/{len(targets)} already-present files."
    )

    if args.mode == "full":
        verify_snirfs(snirfs, args.data_dir)


if __name__ == "__main__":
    main()
