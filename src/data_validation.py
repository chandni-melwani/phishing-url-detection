"""
data_validation.py
==================
Full implementation of Phase 4 Data Audit and Quality Reporting for Stage 1.

Deliverables:
1. Full Data-Integrity and Quality Report for Source A (unconditional quantiles, missing, duplicates).
2. Aggregate Temporal Summary for Source A (all rows, monthly row counts, phishing counts, prevalence).
3. Within-Source-A Leakage Report (exact and normalized duplicates, label conflicts, domain group sizes, published split leakage).
4. Cross-Source Overlap Report (exact/normalized URL matches, label conflicts, registered domain overlap between A and B).
5. Scheme/HTTPS/www Artifact Report on Source A eligible diagnostic subset (A_diag_subset).
6. Shortcut Check on Source A eligible diagnostic subset (A_diag_subset).
7. Evaluation Protocol Proposal (Decision D2 temporal boundaries and D1 provisional recommendation).
"""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tldextract
from sklearn.metrics import roc_auc_score

# Bundled PSL snapshot with zero network calls per AGENTS.md §3.1
_extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)


def canonicalize_url(url: str) -> str:
    """Normalize URL string for duplicate and overlap detection."""
    if not isinstance(url, str):
        return ""
    u = url.strip()
    # Strip URL fragments
    u = re.sub(r"#.*$", "", u)
    # Parse scheme and host
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u_with_scheme = "http://" + u
    else:
        u_with_scheme = u

    try:
        parsed = urllib.parse.urlsplit(u_with_scheme)
        netloc = parsed.netloc.lower()
        path = parsed.path
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{parsed.scheme}://{netloc}{path}{query}"
    except Exception:
        return u.lower()


def extract_registered_domain(url: str) -> str:
    """Extract PSL registered domain using bundled snapshot."""
    if not isinstance(url, str) or not url.strip():
        return ""
    ext = _extractor(url)
    return ext.registered_domain.lower() if ext.registered_domain else ""


def audit_source_a_integrity(df: pd.DataFrame) -> dict[str, Any]:
    """Compute full data-integrity and quality statistics for Source A."""
    total_rows = len(df)
    null_urls = int(df["url"].isna().sum())
    empty_urls = int((df["url"].fillna("").str.strip() == "").sum())

    # Label distribution: PhreshPhish has string labels 'phish' and 'benign'
    # Project convention: 1 = phishing, 0 = legitimate
    label_counts = df["label"].value_counts().to_dict()
    # Normalize labels to integer 1 (phishing) and 0 (benign)
    phish_count = int(label_counts.get("phish", 0) + label_counts.get(1, 0))
    benign_count = int(label_counts.get("benign", 0) + label_counts.get(0, 0))

    # URL string lengths
    lengths = df["url"].fillna("").str.len()
    len_quantiles = {
        "p50": float(lengths.quantile(0.50)),
        "p90": float(lengths.quantile(0.90)),
        "p95": float(lengths.quantile(0.95)),
        "p99": float(lengths.quantile(0.99)),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
    }

    # Non-ASCII characters and punycode
    non_ascii_count = int(df["url"].fillna("").apply(lambda u: not u.isascii()).sum())
    punycode_count = int(df["url"].fillna("").str.contains(r"xn--", case=False, regex=True).sum())

    # Date parsing
    dates = pd.to_datetime(df["date"], errors="coerce")
    date_parse_failures = int(dates.isna().sum())
    min_date = str(dates.min().date()) if not dates.isna().all() else None
    max_date = str(dates.max().date()) if not dates.isna().all() else None

    return {
        "total_rows": total_rows,
        "null_urls": null_urls,
        "empty_urls": empty_urls,
        "label_counts": {"phishing": phish_count, "benign": benign_count},
        "overall_phishing_prevalence": round(phish_count / total_rows, 4) if total_rows > 0 else 0,
        "url_length_quantiles": len_quantiles,
        "non_ascii_url_count": non_ascii_count,
        "punycode_url_count": punycode_count,
        "date_parse_failures": date_parse_failures,
        "min_date": min_date,
        "max_date": max_date,
    }


def aggregate_temporal_summary_source_a(df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Produce monthly total, phishing, benign counts, and monthly prevalence across all rows."""
    df_temp = df.copy()
    df_temp["parsed_date"] = pd.to_datetime(df_temp["date"], errors="coerce")
    df_temp["year_month"] = df_temp["parsed_date"].dt.to_period("M").astype(str)
    df_temp["is_phish"] = df_temp["label"].map({"phish": 1, "benign": 0, 1: 1, 0: 0})

    monthly = df_temp.groupby("year_month").agg(
        total_count=("url", "count"),
        phishing_count=("is_phish", "sum"),
    ).reset_index()

    monthly["benign_count"] = monthly["total_count"] - monthly["phishing_count"]
    monthly["phishing_prevalence"] = (monthly["phishing_count"] / monthly["total_count"]).round(4)

    # Sort chronologically
    monthly = monthly.sort_values("year_month").reset_index(drop=True)
    monthly.to_csv(out_csv, index=False)
    return monthly


def within_source_a_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Measure exact and normalized duplicates, label conflicts, domain group sizes, and published split leakage."""
    total_rows = len(df)
    df_leak = df.copy()
    df_leak["is_phish"] = df_leak["label"].map({"phish": 1, "benign": 0, 1: 1, 0: 0})
    df_leak["norm_url"] = df_leak["url"].apply(canonicalize_url)
    df_leak["registered_domain"] = df_leak["url"].apply(extract_registered_domain)

    # Exact duplicates
    exact_dup_mask = df_leak.duplicated(subset=["url"], keep=False)
    exact_dup_rows = int(exact_dup_mask.sum())
    exact_unique_urls = int(df_leak["url"].nunique())

    # Normalized duplicates
    norm_dup_mask = df_leak.duplicated(subset=["norm_url"], keep=False)
    norm_dup_rows = int(norm_dup_mask.sum())
    norm_unique_urls = int(df_leak["norm_url"].nunique())

    # Label conflicts on normalized URL
    label_grouped = df_leak.groupby("norm_url")["is_phish"].nunique()
    conflicting_urls = label_grouped[label_grouped > 1].index.tolist()
    label_conflict_count = len(conflicting_urls)
    label_conflict_rows = int(df_leak[df_leak["norm_url"].isin(conflicting_urls)].shape[0])

    # Registered domain statistics
    domains = df_leak["registered_domain"]
    domain_counts = domains[domains != ""].value_counts()
    domain_quantiles = {
        "p50": float(domain_counts.quantile(0.50)),
        "p90": float(domain_counts.quantile(0.90)),
        "p95": float(domain_counts.quantile(0.95)),
        "p99": float(domain_counts.quantile(0.99)),
        "max": int(domain_counts.max()),
        "total_unique_domains": int(len(domain_counts)),
    }
    top_20_domains = [{"domain": d, "count": int(c)} for d, c in domain_counts.head(20).items()]

    # Published split audit: check train vs test
    published_audit = {}
    if "published_split" in df_leak.columns:
        train_df = df_leak[df_leak["published_split"] == "train"]
        test_df = df_leak[df_leak["published_split"] == "test"]

        train_dates = pd.to_datetime(train_df["date"], errors="coerce")
        test_dates = pd.to_datetime(test_df["date"], errors="coerce")

        train_min, train_max = str(train_dates.min().date()), str(train_dates.max().date())
        test_min, test_max = str(test_dates.min().date()), str(test_dates.max().date())

        # Exact URL overlap between published train and test
        overlap_urls = set(train_df["url"]).intersection(set(test_df["url"]))
        overlap_norm_urls = set(train_df["norm_url"]).intersection(set(test_df["norm_url"]))

        # Registered domain overlap
        train_domains = set(train_df["registered_domain"][train_df["registered_domain"] != ""])
        test_domains = set(test_df["registered_domain"][test_df["registered_domain"] != ""])
        overlap_domains = train_domains.intersection(test_domains)

        published_audit = {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_date_range": [train_min, train_max],
            "test_date_range": [test_min, test_max],
            "chronological_inversion": test_min < train_max,
            "exact_url_overlap_count": len(overlap_urls),
            "norm_url_overlap_count": len(overlap_norm_urls),
            "registered_domain_overlap_count": len(overlap_domains),
            "registered_domain_overlap_ratio_of_test": round(len(overlap_domains) / len(test_domains), 4) if test_domains else 0,
        }

    return {
        "total_rows": total_rows,
        "exact_duplicate_rows": exact_dup_rows,
        "exact_unique_urls": exact_unique_urls,
        "norm_duplicate_rows": norm_dup_rows,
        "norm_unique_urls": norm_unique_urls,
        "label_conflict_unique_urls": label_conflict_count,
        "label_conflict_affected_rows": label_conflict_rows,
        "domain_group_size_quantiles": domain_quantiles,
        "top_20_domains": top_20_domains,
        "published_split_audit": published_audit,
    }


def cross_source_overlap_report(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    """Measure exact and normalized overlaps, label conflicts, and domain intersection between Source A and B."""
    print("Computing cross-source overlaps (A vs B)...")
    a_norm = df_a["url"].apply(canonicalize_url)
    b_norm = df_b["URL"].apply(canonicalize_url)

    a_label = df_a["label"].map({"phish": 1, "benign": 0, 1: 1, 0: 0})
    b_label = df_b["label"]  # already flipped to 1=phishing in acquisition

    a_doms = df_a["url"].apply(extract_registered_domain)
    b_doms = df_b["URL"].apply(extract_registered_domain)

    # Exact URL matches
    set_a_url = set(df_a["url"])
    set_b_url = set(df_b["URL"])
    exact_matches = set_a_url.intersection(set_b_url)

    # Normalized URL matches
    set_a_norm = set(a_norm)
    set_b_norm = set(b_norm)
    norm_matches = set_a_norm.intersection(set_b_norm)

    # Label conflicts on normalized matches
    df_a_map = pd.Series(a_label.values, index=a_norm).to_dict()
    df_b_map = pd.Series(b_label.values, index=b_norm).to_dict()

    conflict_count = 0
    agreed_phish = 0
    agreed_benign = 0
    for u in norm_matches:
        la = df_a_map.get(u)
        lb = df_b_map.get(u)
        if la is not None and lb is not None:
            if la != lb:
                conflict_count += 1
            elif la == 1:
                agreed_phish += 1
            else:
                agreed_benign += 1

    # Domain intersection
    valid_a_doms = set(a_doms[a_doms != ""])
    valid_b_doms = set(b_doms[b_doms != ""])
    domain_overlap = valid_a_doms.intersection(valid_b_doms)

    return {
        "source_a_rows": len(df_a),
        "source_b_rows": len(df_b),
        "exact_url_overlap_count": len(exact_matches),
        "normalized_url_overlap_count": len(norm_matches),
        "norm_overlap_breakdown": {
            "agreed_phishing": agreed_phish,
            "agreed_benign": agreed_benign,
            "label_conflicts": conflict_count,
        },
        "source_a_unique_domains": len(valid_a_doms),
        "source_b_unique_domains": len(valid_b_doms),
        "registered_domain_intersection_count": len(domain_overlap),
        "domain_overlap_ratio_of_source_b": round(len(domain_overlap) / len(valid_b_doms), 4) if valid_b_doms else 0,
    }


def build_a_diag_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Source A to eligible rows (excluding published test split), take oldest ~60% with deterministic tie-breaking."""
    df_eligible = df.copy()
    if "published_split" in df_eligible.columns:
        df_eligible = df_eligible[df_eligible["published_split"] != "test"]

    # Sort chronologically by date ascending, deterministic tie-breaking on url string ascending
    df_eligible["parsed_date"] = pd.to_datetime(df_eligible["date"], errors="coerce")
    df_eligible = df_eligible.sort_values(by=["parsed_date", "url"], ascending=[True, True]).reset_index(drop=True)

    n_select = int(round(len(df_eligible) * 0.60))
    a_diag = df_eligible.iloc[:n_select].copy()
    return a_diag


def scheme_www_diagnostics_a_diag(df_diag: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Compute scheme, https, and www prevalence conditional on label for A_diag_subset."""
    df = df_diag.copy()
    df["is_phish"] = df["label"].map({"phish": 1, "benign": 0, 1: 1, 0: 0})

    has_scheme = df["url"].str.contains(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", regex=True)
    is_https = df["url"].str.startswith("https://")
    has_www = df["url"].str.contains(r"://www\.|\bwww\.", regex=True)

    df["has_scheme"] = has_scheme
    df["is_https"] = is_https
    df["has_www"] = has_www

    report_rows = []
    for label_val, name in [(0, "benign"), (1, "phishing")]:
        sub = df[df["is_phish"] == label_val]
        n = len(sub)
        report_rows.append({
            "class": name,
            "total_urls": n,
            "has_scheme_count": int(sub["has_scheme"].sum()),
            "has_scheme_pct": round(float(sub["has_scheme"].mean() * 100), 2) if n > 0 else 0,
            "is_https_count": int(sub["is_https"].sum()),
            "is_https_pct": round(float(sub["is_https"].mean() * 100), 2) if n > 0 else 0,
            "has_www_count": int(sub["has_www"].sum()),
            "has_www_pct": round(float(sub["has_www"].mean() * 100), 2) if n > 0 else 0,
        })

    out_df = pd.DataFrame(report_rows)
    out_df.to_csv(out_csv, index=False)
    return out_df


def shortcut_check_a_diag(df_diag: pd.DataFrame) -> dict[str, Any]:
    """Test separability of trivial baselines (URL length, majority) on A_diag_subset."""
    y_true = df_diag["label"].map({"phish": 1, "benign": 0, 1: 1, 0: 0}).values
    lengths = df_diag["url"].fillna("").str.len().values

    # ROC-AUC of raw URL length
    auc_len = float(roc_auc_score(y_true, lengths))

    # Majority baseline ROC-AUC (constant prediction = 0.50)
    return {
        "diagnostic_subset_rows": len(df_diag),
        "phishing_prevalence": round(float(y_true.mean()), 4),
        "url_length_roc_auc": round(auc_len, 4),
        "trivial_length_separable": auc_len > 0.85 or auc_len < 0.15,
        "majority_baseline_roc_auc": 0.50,
    }


def main():
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("=== STARTING STAGE 1 COMPREHENSIVE DATA AUDIT ===")
    from src.data_loader import load_phreshphish, load_phiusiil

    df_a = load_phreshphish()
    df_b = load_phiusiil()
    print(f"Loaded Source A: {df_a.shape}, Source B: {df_b.shape}")

    # 1. Source A Data Integrity
    print("1. Auditing Source A integrity...")
    integrity_a = audit_source_a_integrity(df_a)
    with open(tables_dir / "audit_source_a_integrity.json", "w", encoding="utf-8") as f:
        json.dump(integrity_a, f, indent=2)

    # 2. Aggregate Temporal Summary
    print("2. Generating Source A aggregate temporal summary...")
    monthly_df = aggregate_temporal_summary_source_a(df_a, tables_dir / "temporal_phreshphish.csv")

    # 3. Within-Source-A Leakage
    print("3. Auditing within-Source-A leakage and published split...")
    leakage_a = within_source_a_leakage(df_a)
    with open(tables_dir / "leakage_within_a.json", "w", encoding="utf-8") as f:
        json.dump(leakage_a, f, indent=2)

    # 4. Cross-Source Overlap
    print("4. Auditing cross-source leakage (A vs B)...")
    overlap_ab = cross_source_overlap_report(df_a, df_b)
    with open(tables_dir / "leakage_a_b.json", "w", encoding="utf-8") as f:
        json.dump(overlap_ab, f, indent=2)

    # 5. Build A_diag_subset
    print("5. Constructing A_diag_subset...")
    df_diag = build_a_diag_subset(df_a)
    print(f"   A_diag_subset rows: {len(df_diag):,} (from {len(df_a[df_a['published_split'] != 'test']):,} eligible train rows)")

    # 6. Scheme / www diagnostics on A_diag_subset
    print("6. Computing scheme/www diagnostics on A_diag_subset...")
    scheme_df = scheme_www_diagnostics_a_diag(df_diag, tables_dir / "scheme_www_phreshphish.csv")

    # 7. Shortcut check on A_diag_subset
    print("7. Running shortcut check on A_diag_subset...")
    shortcut_res = shortcut_check_a_diag(df_diag)
    with open(tables_dir / "shortcut_phreshphish.json", "w", encoding="utf-8") as f:
        json.dump(shortcut_res, f, indent=2)

    print("\nStage 1 data audit complete. All result tables written to results/tables/.")


if __name__ == "__main__":
    main()
