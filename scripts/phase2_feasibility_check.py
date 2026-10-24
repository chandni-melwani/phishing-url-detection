"""
phase2_feasibility_check.py
===========================
Consolidated Phase 2 script for:
1. Pinned PhreshPhish dataset metadata and Parquet column-projection feasibility test.
2. UCI PhiUSIIL dataset metadata inspection.

Strict Scope & Invariants:
- Accesses ONLY Hugging Face Hub (pinned commit eca603e0ecd4f698f8d4d226c088659e72681239)
  and UCI official repository metadata.
- Reads ONLY row group 0 and columns ['url', 'label', 'date'] from a single shard (train-000.parquet).
- Validates HTTP 206 Partial Content and Content-Range matching before consuming response body.
- Guards against unbounded read(-1) requests.
- Never retrieves, unpacks, or caches the 'html' column.
- Measures HTTP response-body bytes received (excluding TLS/header framing) and application bytes.
- Correctly computes row group 0 Parquet column-chunk byte extents (including dictionary pages).
- Zero full dataset scanning or saving; zero experimental split creation.
"""

from __future__ import annotations

import io
import json
import re
import time
import tracemalloc
import urllib.request
from typing import Any

import pyarrow.parquet as pq

PHRESHPHISH_PINNED_COMMIT = "eca603e0ecd4f698f8d4d226c088659e72681239"
SAMPLE_SHARD = "data/train-000.parquet"
UCI_METADATA_URL = "https://archive.ics.uci.edu/api/dataset?id=967"

# Strict safety ceiling for this single feasibility test (5 MB max request)
MAX_PERMITTED_SINGLE_REQUEST_BYTES = 5 * 1024 * 1024


class InstrumentedHttpReader(io.RawIOBase):
    """A random-access read-only stream backed strictly by verified HTTP 206 Range requests."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        self._size: int | None = None

        self.http_requests_log: list[dict[str, Any]] = []
        self.total_http_body_bytes_received: int = 0
        self.total_app_bytes_consumed: int = 0
        self.forbidden_intervals: list[tuple[int, int]] = []

    def set_forbidden_interval(self, start: int, end_exclusive: int) -> None:
        """Register a half-open byte interval [start, end_exclusive) that must NEVER be requested."""
        if start >= 0 and end_exclusive > start:
            self.forbidden_intervals.append((start, end_exclusive))

    @property
    def size(self) -> int:
        if self._size is None:
            req = urllib.request.Request(self.url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp:
                self._size = int(resp.headers.get("Content-Length", 0))
        return self._size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        total_len = self.size
        if self.position >= total_len:
            return b""

        # Guard against unbounded reads
        if size < 0:
            raise ValueError(
                f"Unbounded read({size}) is forbidden during feasibility test to prevent downloading the full file."
            )

        if size > MAX_PERMITTED_SINGLE_REQUEST_BYTES:
            raise ValueError(
                f"Requested read size {size} exceeds safety ceiling {MAX_PERMITTED_SINGLE_REQUEST_BYTES} bytes."
            )

        start_pos = self.position
        end_pos = min(self.position + size - 1, total_len - 1)
        expected_len = end_pos - start_pos + 1
        req_end_exclusive = end_pos + 1

        # PRE-REQUEST GUARD: Half-open interval [start_pos, req_end_exclusive) vs [f_start, f_end)
        for f_start, f_end in self.forbidden_intervals:
            if start_pos < f_end and req_end_exclusive > f_start:
                raise RuntimeError(
                    f"PRE-REQUEST GUARD TRIGGERED: Requested range [{start_pos}, {req_end_exclusive}) intersects "
                    f"forbidden HTML column interval [{f_start}, {f_end}). Aborting BEFORE sending request."
                )

        range_header = f"bytes={start_pos}-{end_pos}"
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Range": range_header,
            },
        )

        with urllib.request.urlopen(req) as resp:
            # Requirement 2: Validate status and Content-Range BEFORE reading body
            if resp.status != 206:
                raise RuntimeError(
                    f"Server returned HTTP {resp.status} instead of expected HTTP 206 Partial Content. "
                    "Aborting to avoid full-file transfer."
                )

            # Safeguard 1: Validate Content-Length header against expected length when present
            content_length_header = resp.headers.get("Content-Length")
            if content_length_header is not None:
                content_length_val = int(content_length_header)
                if content_length_val != expected_len:
                    raise RuntimeError(
                        f"Server Content-Length {content_length_val} != expected range length {expected_len}. Aborting."
                    )

            content_range = resp.headers.get("Content-Range", "")
            match = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", content_range)
            if not match:
                raise RuntimeError(
                    f"Server returned invalid or missing Content-Range: '{content_range}'. Aborting."
                )

            resp_start, resp_end = int(match.group(1)), int(match.group(2))
            if resp_start != start_pos or resp_end != end_pos:
                raise RuntimeError(
                    f"Server Content-Range bytes {resp_start}-{resp_end} does not match requested range {start_pos}-{end_pos}. Aborting."
                )

            # Verified: safely consume exactly expected_len (read at most expected_len + 1 to detect over-delivery)
            data = resp.read(expected_len + 1)
            bytes_received = len(data)
            if bytes_received != expected_len:
                raise RuntimeError(
                    f"Received body length {bytes_received} != expected range length {expected_len}. Aborting."
                )

        self.http_requests_log.append({
            "requested_range": (start_pos, end_pos),
            "range_header": range_header,
            "status_code": resp.status,
            "content_range_header": content_range,
            "response_body_bytes": bytes_received,
        })
        self.total_http_body_bytes_received += bytes_received
        self.total_app_bytes_consumed += len(data)
        self.position += len(data)
        return data


def run_phreshphish_feasibility() -> dict[str, Any]:
    url = f"https://huggingface.co/datasets/phreshphish/phreshphish/resolve/{PHRESHPHISH_PINNED_COMMIT}/{SAMPLE_SHARD}"

    reader = InstrumentedHttpReader(url)
    tracemalloc.start()
    t0 = time.time()

    # Step 1: Open Parquet file metadata via range requests
    pf = pq.ParquetFile(reader)
    schema_names = pf.schema.names
    num_rows_total = pf.metadata.num_rows
    num_row_groups = pf.num_row_groups

    if num_row_groups < 1:
        raise RuntimeError("Sample shard has 0 row groups.")

    # Step 2: Inspect Row Group 0 metadata before projecting
    rg0 = pf.metadata.row_group(0)
    rg0_rows = rg0.num_rows

    col_intervals: dict[str, dict[str, Any]] = {}
    for i in range(rg0.num_columns):
        c = rg0.column(i)
        dict_offset = c.dictionary_page_offset
        data_offset = c.data_page_offset
        if dict_offset is not None and dict_offset > 0:
            chunk_start = dict_offset
        else:
            chunk_start = data_offset

        chunk_len = c.total_compressed_size
        chunk_end = chunk_start + chunk_len

        col_intervals[c.path_in_schema] = {
            "dict_offset": dict_offset,
            "data_offset": data_offset,
            "start_offset": chunk_start,
            "end_offset": chunk_end,
            "compressed_size": chunk_len,
            "uncompressed_size": c.total_uncompressed_size,
        }

    # Sum compressed size of the 3 approved columns
    approved_cols = ["url", "label", "date"]
    expected_projected_bytes = sum(col_intervals[c]["compressed_size"] for c in approved_cols if c in col_intervals)

    # Safety stop check: if approved columns in RG0 exceed 50 MB, stop
    if expected_projected_bytes > 50 * 1024 * 1024:
        raise RuntimeError(
            f"Expected projected data for RG0 ({expected_projected_bytes} bytes) exceeds safety ceiling."
        )

    # PRE-REQUEST GUARD CONFIGURATION: Fail-closed check and register HTML forbidden interval
    if "html" not in col_intervals:
        raise RuntimeError("HTML column not found in Row Group 0 metadata. Cannot safely establish exclusion.")
    html_info = col_intervals["html"]
    html_start = html_info.get("start_offset", 0)
    html_end = html_info.get("end_offset", 0)
    html_compressed = html_info.get("compressed_size", 0)

    if html_start <= 0 or html_end <= html_start or html_compressed <= 0:
        raise RuntimeError(
            f"Invalid HTML column chunk offsets [{html_start}, {html_end}], compressed={html_compressed}. Aborting."
        )

    # Arm reader with forbidden HTML half-open interval [html_start, html_end) BEFORE reading row group
    reader.set_forbidden_interval(html_start, html_end)

    # Step 3: Project ONLY Row Group 0 with approved columns (guard active on all requests)
    tbl = pf.read_row_group(0, columns=approved_cols)

    elapsed = time.time() - t0
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Step 4: Post-read verification check using half-open intervals
    html_overlap_requests: list[dict[str, Any]] = []
    for r in reader.http_requests_log:
        req_start, req_end = r["requested_range"]
        req_end_exclusive = req_end + 1
        if req_start < html_end and req_end_exclusive > html_start:
            overlap_start = max(req_start, html_start)
            overlap_end = min(req_end_exclusive, html_end)
            html_overlap_requests.append({
                "request_range": (req_start, req_end),
                "overlap_bytes": overlap_end - overlap_start,
            })

    if len(html_overlap_requests) == 0:
        html_boundary_status = "CONFIRMED_ZERO_HTML_BYTES_TRANSFERRED"
    else:
        html_boundary_status = "INCONCLUSIVE_OR_OVERLAPPED"

    return {
        "dataset": "phreshphish",
        "pinned_commit": PHRESHPHISH_PINNED_COMMIT,
        "sample_shard": SAMPLE_SHARD,
        "shard_total_file_size": reader.size,
        "schema_columns": schema_names,
        "num_rows_shard_total": num_rows_total,
        "num_row_groups": num_row_groups,
        "row_group_0_rows": rg0_rows,
        "columns_projected": tbl.column_names,
        "sample_row_0": {k: tbl[k][0].as_py() for k in tbl.column_names},
        "table_in_memory_bytes": tbl.nbytes,
        "num_http_range_requests": len(reader.http_requests_log),
        "http_response_body_bytes_received": reader.total_http_body_bytes_received,
        "application_bytes_consumed": reader.total_app_bytes_consumed,
        "measurement_notes": "http_response_body_bytes_received measures verified HTTP 206 body bytes; excludes TLS framing and HTTP headers. application_bytes_consumed measures bytes delivered to PyArrow.",
        "rg0_html_column_extent": (html_start, html_end),
        "rg0_html_column_compressed_bytes": html_info.get("compressed_size", 0),
        "rg0_html_column_uncompressed_bytes": html_info.get("uncompressed_size", 0),
        "html_boundary_status": html_boundary_status,
        "html_overlap_details": html_overlap_requests,
        "elapsed_seconds": round(elapsed, 3),
        "python_tracked_peak_memory_mb": round(peak_mem / (1024 * 1024), 3),
        "memory_notes": "python_tracked_peak_memory_mb measures peak allocations tracked by tracemalloc inside Python runtime; does not measure total OS process working set.",
        "http_requests_summary": [
            {
                "range": r["range_header"],
                "bytes": r["response_body_bytes"],
                "content_range": r["content_range_header"],
            }
            for r in reader.http_requests_log
        ],
    }


def run_uci_metadata_check() -> dict[str, Any]:
    t0 = time.time()
    req = urllib.request.Request(UCI_METADATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        body = resp.read()
        data = json.loads(body.decode("utf-8"))
    elapsed = time.time() - t0

    meta = data.get("data", {})
    return {
        "dataset": "phiusiil",
        "name": meta.get("name"),
        "id": meta.get("id"),
        "num_instances": meta.get("num_instances"),
        "num_features": meta.get("num_features"),
        "repository_url": meta.get("repository_url"),
        "metadata_bytes_transferred": len(body),
        "elapsed_seconds": round(elapsed, 3),
    }


def main() -> None:
    print("=== STARTING CONSOLIDATED PHASE 2 FEASIBILITY OPERATION ===")
    phresh_results = run_phreshphish_feasibility()
    uci_results = run_uci_metadata_check()

    print("\n--- PHRESHPHISH FEASIBILITY RESULTS (MEASURED) ---")
    print(f"  Pinned Commit:                            {phresh_results['pinned_commit']}")
    print(f"  Sample Shard:                             {phresh_results['sample_shard']}")
    print(f"  Remote Shard Total File Size:             {phresh_results['shard_total_file_size']:,} bytes (~{phresh_results['shard_total_file_size'] / (1024*1024):.2f} MB)")
    print(f"  Row Group 0 Rows:                         {phresh_results['row_group_0_rows']:,}")
    print(f"  Columns Projected:                        {phresh_results['columns_projected']}")
    print(f"  RG0 HTML Column Range (Start, End):       {phresh_results['rg0_html_column_extent']}")
    print(f"  RG0 HTML Column Compressed Size:          {phresh_results['rg0_html_column_compressed_bytes']:,} bytes (~{phresh_results['rg0_html_column_compressed_bytes'] / (1024*1024):.2f} MB)")
    print(f"  Number of HTTP Range Requests:            {phresh_results['num_http_range_requests']}")
    print(f"  HTTP Response-Body Bytes Received:        {phresh_results['http_response_body_bytes_received']:,} bytes (~{phresh_results['http_response_body_bytes_received'] / 1024:.2f} KB)")
    print(f"  Application Bytes Consumed:               {phresh_results['application_bytes_consumed']:,} bytes")
    print(f"  HTML Boundary Status:                     {phresh_results['html_boundary_status']}")
    print(f"  Table In-Memory Size:                     {phresh_results['table_in_memory_bytes']:,} bytes")
    print(f"  Python-Tracked Peak Memory:               {phresh_results['python_tracked_peak_memory_mb']} MB")
    print(f"  Elapsed Time:                             {phresh_results['elapsed_seconds']} s")
    print(f"  Sample Record:                            {phresh_results['sample_row_0']}")

    print("\n  HTTP Range Requests Detail:")
    for req in phresh_results["http_requests_summary"]:
        print(f"    {req['range']} -> Content-Range: {req['content_range']} ({req['bytes']:,} bytes)")

    print("\n--- UCI PHIUSIIL METADATA RESULTS (MEASURED) ---")
    print(f"  Dataset Name:                             {uci_results['name']}")
    print(f"  Reported Instances:                       {uci_results['num_instances']:,}")
    print(f"  Reported Features:                        {uci_results['num_features']}")
    print(f"  Repository URL:                           {uci_results['repository_url']}")
    print(f"  Metadata Bytes Received:                  {uci_results['metadata_bytes_transferred']:,} bytes")
    print(f"  Elapsed Time:                             {uci_results['elapsed_seconds']} s")

    summary = {"phreshphish": phresh_results, "phiusiil": uci_results}
    with open("results/tables/phase2_feasibility_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\nSaved summary to results/tables/phase2_feasibility_summary.json")


if __name__ == "__main__":
    main()
