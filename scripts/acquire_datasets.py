"""
acquire_datasets.py
===================
Executes Phase 3 raw dataset acquisition:
[A] Source A (PhreshPhish):
    Iterates over all 77 remote Parquet shards at pinned commit eca603e0ecd4f698f8d4d226c088659e72681239.
    Reads ONLY the 'url', 'label', 'date' column chunks via Parquet column projection.
    Retains 'split' provenance column ('train' vs 'test') from the shard name.
    Saves data/raw/phreshphish_raw.parquet with SHA-256 checksum recorded.
    Keeps dates as dates.

[B] Source B (PhiUSIIL):
    Downloads the official archive from UCI (static/public/967/phiusiil+phishing+url+dataset.zip).
    Verifies download <= 500 MB.
    Extracts only 'URL' and 'label' columns from the CSV.
    Flips label convention: 1 (legitimate) -> 0, 0 (phishing) -> 1, so 1 = phishing.
    Deletes the zip and temporary CSV.
    Saves data/raw/phiusiil_raw.parquet with SHA-256 checksum recorded.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PINNED_SHA = "eca603e0ecd4f698f8d4d226c088659e72681239"
SURVEY_PATH = "results/tables/phase2_footer_survey.json"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
RAW_DIR = Path("data/raw")


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def acquire_phreshphish() -> dict:
    print("\n--- ACQUIRING SOURCE A: PHRESHPHISH (COLUMNS: url, label, date) ---")
    t0 = time.time()
    with open(SURVEY_PATH, "r", encoding="utf-8") as f:
        survey = json.load(f)

    shards = survey["shards"]
    print(f"Loading approved columns from {len(shards)} shards via pyarrow dataset/parquet...")

    all_dfs = []
    total_wire_bytes = 0

    import fsspec

    fs = fsspec.filesystem("https")
    for idx, s in enumerate(shards, 1):
        rfilename = s["shard"]
        split = s["split"]
        url = f"https://huggingface.co/datasets/phreshphish/phreshphish/resolve/{PINNED_SHA}/{rfilename}"

        # Open remote file stream via fsspec and project only approved columns
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=["url", "label", "date"])

        df = tbl.to_pandas()
        df["published_split"] = split
        all_dfs.append(df)

        if idx % 10 == 0 or idx == len(shards):
            print(f"  Processed {idx}/{len(shards)} shards ({sum(len(d) for d in all_dfs):,} rows)...")

    combined_df = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0

    out_path = RAW_DIR / "phreshphish_raw.parquet"
    combined_df.to_parquet(out_path, index=False)
    file_size = out_path.stat().st_size
    file_sha = sha256_file(out_path)

    print(f"Source A saved to {out_path}: {len(combined_df):,} rows, {file_size:,} bytes, SHA-256: {file_sha}")

    return {
        "dataset": "phreshphish",
        "pinned_commit": PINNED_SHA,
        "rows": len(combined_df),
        "columns": list(combined_df.columns),
        "output_path": str(out_path),
        "file_size_bytes": file_size,
        "sha256": file_sha,
        "elapsed_seconds": round(elapsed, 2),
    }


def acquire_phiusiil() -> dict:
    print("\n--- ACQUIRING SOURCE B: PHIUSIIL (UCI ID 967) ---")
    t0 = time.time()
    zip_dest = RAW_DIR / "phiusiil_temp.zip"

    print(f"Streaming UCI archive from {UCI_ZIP_URL}...")
    req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})

    total_downloaded = 0
    with urllib.request.urlopen(req) as resp, open(zip_dest, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            total_downloaded += len(chunk)
            if total_downloaded > 500 * 1024 * 1024:
                raise RuntimeError("UCI zip download exceeded 500 MB safety limit! Aborting.")

    zip_sha = sha256_file(zip_dest)
    print(f"Downloaded UCI archive: {total_downloaded:,} bytes, SHA-256: {zip_sha}")

    # Extract CSV and load only URL and label
    with zipfile.ZipFile(zip_dest, "r") as z:
        csv_names = [n for n in z.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV file found in UCI zip: {z.namelist()}")
        csv_target = csv_names[0]
        print(f"Extracting {csv_target}...")
        with z.open(csv_target) as csv_f:
            df = pd.read_csv(csv_f, usecols=["URL", "label"])

    # Label convention flip: PhiUSIIL has 1 = legitimate, 0 = phishing.
    # Project rule: 1 = phishing, 0 = legitimate.
    print(f"Raw PhiUSIIL label distribution:\n{df['label'].value_counts().to_dict()}")
    df["label"] = df["label"].map({1: 0, 0: 1})
    print(f"Flipped label distribution (1=phishing):\n{df['label'].value_counts().to_dict()}")

    # Delete temporary zip
    if zip_dest.exists():
        os.remove(zip_dest)

    out_path = RAW_DIR / "phiusiil_raw.parquet"
    df.to_parquet(out_path, index=False)
    file_size = out_path.stat().st_size
    file_sha = sha256_file(out_path)

    elapsed = time.time() - t0
    print(f"Source B saved to {out_path}: {len(df):,} rows, {file_size:,} bytes, SHA-256: {file_sha}")

    return {
        "dataset": "phiusiil",
        "uci_id": 967,
        "archive_download_bytes": total_downloaded,
        "archive_sha256": zip_sha,
        "rows": len(df),
        "columns": list(df.columns),
        "output_path": str(out_path),
        "file_size_bytes": file_size,
        "sha256": file_sha,
        "elapsed_seconds": round(elapsed, 2),
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    res_a = acquire_phreshphish()
    res_b = acquire_phiusiil()

    summary = {"source_a": res_a, "source_b": res_b}
    out_summary = Path("results/tables/phase3_acquisition_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPhase 3 acquisition complete. Summary saved to {out_summary}")


if __name__ == "__main__":
    main()
