"""
preprocessing.py
================
URL canonicalization, cleaning, and metadata extraction (Stage 2).

Conforms to AGENTS.md §3.1 and Decision D1 Option A:
- Strip scheme ('http://', 'https://') and 'www.' prefix during canonicalization
  for core features.
- Preserve boolean indicator flags ('has_scheme', 'is_https', 'has_www') as
  metadata for the Stage 2 B_dev ablation study and reference.
- Extract PSL registered domain strictly via bundled snapshot of tldextract (no network calls).
- Remove exact duplicates and normalized-URL duplicates deterministically.
- Purge conflicting labels (where the same normalized URL has multiple labels).
- Keep metadata: source_id, date, registered_domain, has_scheme, is_https, has_www.
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any, Tuple

import pandas as pd
import tldextract

# Module-level extractor configured with NO network access (AGENTS.md §3.1)
_extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)


def extract_url_flags(raw_url: str) -> dict[str, bool]:
    """Extract scheme and www indicators from the raw URL before stripping.
    
    Used for metadata preservation and Stage 2 B_dev ablation study (Decision D1 Option A).
    """
    if not isinstance(raw_url, str):
        return {"has_scheme": False, "is_https": False, "has_www": False}
    
    u = raw_url.strip()
    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u))
    is_https = bool(re.match(r"^https://", u, re.IGNORECASE))
    
    # Check for www. prefix: either after scheme (e.g. http://www. or https://www.) or at start
    has_www = bool(re.search(r"://www\.|\bwww\.", u, re.IGNORECASE))
    
    return {
        "has_scheme": has_scheme,
        "is_https": is_https,
        "has_www": has_www,
    }


def canonicalize_url(raw_url: str) -> str:
    """Return canonicalized URL string according to AGENTS.md §3.1 & Decision D1 Option A.

    Canonicalization steps:
    1. Trim whitespace.
    2. Remove URL fragment (#...).
    3. Ensure a scheme prefix exists solely for reliable urllib.parse decomposition.
    4. Decompose with urllib.parse:
       - Lowercase the hostname.
       - Strip port default (e.g., :80 for http, :443 for https) if present, or keep explicit port.
       - Normalize empty path to '' or preserve path.
    5. Per Decision D1 Option A:
       - Strip the scheme prefix ('http://', 'https://').
       - Strip leading 'www.' from hostname (e.g., 'www.example.com' -> 'example.com').
    6. Reconstruct normalized string as '{clean_host}{path}{query}'.
    """
    if not isinstance(raw_url, str):
        return ""
    
    u = raw_url.strip()
    if not u:
        return ""
    
    # 2. Strip fragment
    u = re.sub(r"#.*$", "", u)
    
    # 3. Add scheme sentinel if missing for parsing
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u_parse = "http://" + u
    else:
        u_parse = u

    try:
        parsed = urllib.parse.urlsplit(u_parse)
        netloc = parsed.netloc.lower()
        path = parsed.path
        query = f"?{parsed.query}" if parsed.query else ""
    except Exception:
        # Fallback for bizarre URLs
        netloc = u.lower()
        path = ""
        query = ""

    # 5. Decision D1 Option A: Strip www. prefix from netloc
    if netloc.startswith("www."):
        netloc = netloc[4:]
    elif "@www." in netloc:
        user_info, host_part = netloc.split("@www.", 1)
        netloc = f"{user_info}@{host_part}"

    # Return canonicalized representation without scheme or www
    canonical = f"{netloc}{path}{query}".strip()
    return canonical


def extract_registered_domain(url_or_host: str) -> str:
    """Extract registered domain via bundled Public Suffix List snapshot.

    Never splits hostnames naively on dots. Never makes network calls.
    Returns registered domain (e.g. 'google.com', 'amazon.co.uk') or empty string.
    """
    if not isinstance(url_or_host, str) or not url_or_host.strip():
        return ""
    
    # If string doesn't contain a scheme, add one so tldextract parses host accurately
    u = url_or_host.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "http://" + u

    ext = _extractor(u)
    return ext.registered_domain.lower() if ext.registered_domain else ""


def clean_dataframe(
    df: pd.DataFrame,
    url_col: str,
    label_col: str,
    source_id: str,
    date_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and canonicalize a raw source dataframe deterministically.

    Steps:
    1. Standardize columns: ensure raw URL, integer label (1=phishing, 0=benign).
    2. Extract scheme/https/www indicator flags from raw URL.
    3. Canonicalize URL (Decision D1 Option A).
    4. Extract PSL registered domain.
    5. Deduplication and Label Conflict Purging:
       - Drop exact duplicates (by raw URL).
       - Identify normalized-URL label conflicts: drop all rows associated with conflicting normalized URLs.
       - Drop normalized duplicates (retaining the first deterministic occurrence).
    6. Return cleaned DataFrame and comprehensive cleaning accounting dictionary.
    """
    total_raw_rows = len(df)
    work_df = df.copy()

    # Ensure URL is string
    work_df["url_raw"] = work_df[url_col].astype(str)

    # Standardize label to int
    if work_df[label_col].dtype == object or isinstance(work_df[label_col].iloc[0], str):
        work_df["label"] = work_df[label_col].map({"phish": 1, "benign": 0, "1": 1, "0": 0, 1: 1, 0: 0}).astype(int)
    else:
        work_df["label"] = work_df[label_col].astype(int)

    # Extract flags
    flags = work_df["url_raw"].apply(extract_url_flags)
    work_df["has_scheme"] = [f["has_scheme"] for f in flags]
    work_df["is_https"] = [f["is_https"] for f in flags]
    work_df["has_www"] = [f["has_www"] for f in flags]

    # Canonicalize
    work_df["url_canonical"] = work_df["url_raw"].apply(canonicalize_url)

    # Registered domain
    work_df["registered_domain"] = work_df["url_raw"].apply(extract_registered_domain)
    work_df["source_id"] = source_id

    # Date handling
    if date_col and date_col in work_df.columns:
        work_df["date"] = pd.to_datetime(work_df[date_col], errors="coerce")
    else:
        work_df["date"] = pd.NaT

    # 1. Exact duplicates removal
    exact_dup_mask = work_df.duplicated(subset=["url_raw"], keep="first")
    exact_dups_removed = int(exact_dup_mask.sum())
    work_df = work_df[~exact_dup_mask].copy()

    # 2. Conflicting label removal on normalized URL
    norm_labels = work_df.groupby("url_canonical")["label"].nunique()
    conflict_canonical = norm_labels[norm_labels > 1].index
    conflict_mask = work_df["url_canonical"].isin(conflict_canonical)
    conflict_rows_removed = int(conflict_mask.sum())
    conflict_urls_count = len(conflict_canonical)
    work_df = work_df[~conflict_mask].copy()

    # 3. Normalized duplicates removal
    norm_dup_mask = work_df.duplicated(subset=["url_canonical"], keep="first")
    norm_dups_removed = int(norm_dup_mask.sum())
    work_df = work_df[~norm_dup_mask].copy()

    # Sort deterministically by canonical URL
    work_df = work_df.sort_values(by=["url_canonical"]).reset_index(drop=True)

    # Retain final column ordering
    cols = [
        "url_raw",
        "url_canonical",
        "label",
        "registered_domain",
        "source_id",
        "date",
        "has_scheme",
        "is_https",
        "has_www",
    ]
    if "published_split" in df.columns:
        work_df["published_split"] = df.loc[work_df.index, "published_split"].values
        cols.append("published_split")

    final_df = work_df[[c for c in cols if c in work_df.columns]].copy()

    stats = {
        "source_id": source_id,
        "total_raw_rows": total_raw_rows,
        "exact_duplicates_removed": exact_dups_removed,
        "label_conflict_unique_urls": conflict_urls_count,
        "label_conflict_rows_removed": conflict_rows_removed,
        "normalized_duplicates_removed": norm_dups_removed,
        "final_clean_rows": len(final_df),
        "phishing_count": int((final_df["label"] == 1).sum()),
        "benign_count": int((final_df["label"] == 0).sum()),
        "phishing_prevalence": round(float((final_df["label"] == 1).mean()), 4),
        "unique_registered_domains": int(final_df["registered_domain"].nunique()),
    }

    return final_df, stats
