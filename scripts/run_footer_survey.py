"""
run_footer_survey.py
====================
Surveys all 77 Parquet shards in phreshphish/phreshphish at pinned commit
eca603e0ecd4f698f8d4d226c088659e72681239.

Reads ONLY the footer via HTTP Range requests.
Measures per shard:
- split ('train' or 'test')
- rows per row group
- total rows
- compressed size of url, label, and date column chunks
- compressed size of the html column chunk
- footer bytes transferred

Saves aggregates and per-shard metadata table to:
results/tables/phase2_footer_survey.json
"""

import io
import json
import re
import struct
import time
import urllib.request
import pyarrow.parquet as pq

PINNED_SHA = "eca603e0ecd4f698f8d4d226c088659e72681239"
REPO_API_URL = "https://huggingface.co/api/datasets/phreshphish/phreshphish"


def get_shard_list():
    req = urllib.request.Request(REPO_API_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    shards = [
        s["rfilename"]
        for s in data.get("siblings", [])
        if s.get("rfilename", "").startswith("data/") and s.get("rfilename", "").endswith(".parquet")
    ]
    shards.sort()
    return shards


def read_exact_range(url, start_pos, end_pos):
    expected_len = end_pos - start_pos + 1
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start_pos}-{end_pos}"},
    )
    with urllib.request.urlopen(req) as resp:
        if resp.status != 206:
            raise RuntimeError(f"Expected HTTP 206, got {resp.status}")
        data = resp.read(expected_len + 1)
        if len(data) != expected_len:
            raise RuntimeError(f"Length mismatch: {len(data)} != {expected_len}")
        return data


def survey_shard(shard_rfilename):
    url = f"https://huggingface.co/datasets/phreshphish/phreshphish/resolve/{PINNED_SHA}/{shard_rfilename}"

    # Get total file size via HEAD
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(head_req) as resp:
        file_size = int(resp.headers.get("Content-Length", 0))

    # Read trailing 8 bytes to get exact metadata length L
    tail_8 = read_exact_range(url, file_size - 8, file_size - 1)
    if tail_8[4:] != b"PAR1":
        # Fallback to reading 64 KB from EOF if magic bytes aren't standard trailing
        footer_bytes_to_read = min(65536, file_size)
        footer_raw = read_exact_range(url, file_size - footer_bytes_to_read, file_size - 1)
        total_footer_wire_bytes = 8 + footer_bytes_to_read
    else:
        meta_len = struct.unpack("<I", tail_8[:4])[0]
        footer_bytes_to_read = meta_len + 8
        footer_raw = read_exact_range(url, file_size - footer_bytes_to_read, file_size - 1)
        total_footer_wire_bytes = 8 + footer_bytes_to_read

    # Parse metadata from bytes
    pf = pq.ParquetFile(io.BytesIO(footer_raw))
    meta = pf.metadata

    split = "train" if "train" in shard_rfilename else "test"
    total_rows = meta.num_rows
    num_rg = meta.num_row_groups
    rg_rows = [meta.row_group(i).num_rows for i in range(num_rg)]

    compressed_url = 0
    compressed_label = 0
    compressed_date = 0
    compressed_html = 0

    for i in range(num_rg):
        rg = meta.row_group(i)
        for c_idx in range(rg.num_columns):
            col = rg.column(c_idx)
            path = col.path_in_schema
            if path == "url":
                compressed_url += col.total_compressed_size
            elif path == "label":
                compressed_label += col.total_compressed_size
            elif path == "date":
                compressed_date += col.total_compressed_size
            elif path == "html":
                compressed_html += col.total_compressed_size

    return {
        "shard": shard_rfilename,
        "split": split,
        "file_size_bytes": file_size,
        "total_rows": total_rows,
        "num_row_groups": num_rg,
        "rows_per_row_group": rg_rows,
        "compressed_url_bytes": compressed_url,
        "compressed_label_bytes": compressed_label,
        "compressed_date_bytes": compressed_date,
        "compressed_approved_total_bytes": compressed_url + compressed_label + compressed_date,
        "compressed_html_bytes": compressed_html,
        "footer_wire_bytes_transferred": total_footer_wire_bytes,
    }


def main():
    print("=== STARTING FULL FOOTER SURVEY ACROSS ALL SHARDS ===")
    t0 = time.time()
    shards = get_shard_list()
    print(f"Discovered {len(shards)} Parquet shards at commit {PINNED_SHA[:8]}...")

    shard_results = []
    for idx, s in enumerate(shards, 1):
        res = survey_shard(s)
        shard_results.append(res)
        if idx % 10 == 0 or idx == len(shards):
            print(f"  Surveyed {idx}/{len(shards)} shards...")

    elapsed = time.time() - t0

    # Aggregates
    total_rows = sum(r["total_rows"] for r in shard_results)
    train_rows = sum(r["total_rows"] for r in shard_results if r["split"] == "train")
    test_rows = sum(r["total_rows"] for r in shard_results if r["split"] == "test")
    total_approved_bytes = sum(r["compressed_approved_total_bytes"] for r in shard_results)
    total_html_compressed_bytes = sum(r["compressed_html_bytes"] for r in shard_results)
    total_footer_transferred = sum(r["footer_wire_bytes_transferred"] for r in shard_results)
    total_remote_file_size = sum(r["file_size_bytes"] for r in shard_results)

    summary = {
        "dataset": "phreshphish/phreshphish",
        "pinned_commit": PINNED_SHA,
        "total_shards": len(shard_results),
        "train_shards": sum(1 for r in shard_results if r["split"] == "train"),
        "test_shards": sum(1 for r in shard_results if r["split"] == "test"),
        "total_rows": total_rows,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "total_remote_file_size_bytes": total_remote_file_size,
        "total_approved_compressed_bytes": total_approved_bytes,
        "total_html_compressed_bytes": total_html_compressed_bytes,
        "total_footer_survey_bytes_transferred": total_footer_transferred,
        "survey_elapsed_seconds": round(elapsed, 2),
        "shards": shard_results,
    }

    with open("results/tables/phase2_footer_survey.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n--- FOOTER SURVEY AGGREGATE RESULTS (MEASURED) ---")
    print(f"  Total Shards:                      {len(shard_results)}")
    print(f"  Total Rows:                        {total_rows:,} (Train: {train_rows:,}, Test: {test_rows:,})")
    print(f"  Total Remote Dataset Size:         {total_remote_file_size:,} bytes (~{total_remote_file_size / (1024*1024*1024):.2f} GB)")
    print(f"  HTML Column Compressed Total:      {total_html_compressed_bytes:,} bytes (~{total_html_compressed_bytes / (1024*1024*1024):.2f} GB)")
    print(f"  Approved Chunks (url+label+date):  {total_approved_bytes:,} bytes (~{total_approved_bytes / (1024*1024):.2f} MB)")
    print(f"  Footer Survey Wire Bytes:          {total_footer_transferred:,} bytes (~{total_footer_transferred / (1024*1024):.2f} MB)")
    print(f"  Elapsed Time:                      {elapsed:.2f} s")
    print("Saved to results/tables/phase2_footer_survey.json")


if __name__ == "__main__":
    main()
