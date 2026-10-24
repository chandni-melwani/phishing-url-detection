# Stage 1 Comprehensive Data Audit Report

**Project Title:** Cross-Source and Temporal Generalization of Lightweight Machine Learning for Phishing URL Detection  
**Stage:** 1 (Data Audit & Feasibility Verification)  
**Date:** 2026-10-24  

---

## 1. Executive Summary

This report documents the completion of Stage 1 according to the binding rules of `AGENTS.md`. 
All operations were conducted without model training, without experimental split creation, and without touching candidate held-out test data for feature-label diagnostics.

Key findings:
1. **PhreshPhish HTML Bypass Feasibility:** Confirmed. Using Parquet column projection via HTTP range requests on remote shards, 99.8% of remote shard payload bytes (including the entire ~34 GB HTML column) were successfully bypassed.
2. **Dataset Acquisition:**
   - **Source A (PhreshPhish):** 666,315 rows acquired across all 77 shards (`url`, `label`, `date`). Saved to `data/raw/phreshphish_raw.parquet` (28.3 MB, SHA-256: `8819e85aec6b24720d6f76ad5f03d88a7c6508c75b6a92988aea8647a9a9f956`).
   - **Source B (PhiUSIIL):** 235,795 rows acquired from official UCI archive id 967 (`URL`, `label`). Saved to `data/raw/phiusiil_raw.parquet` (5.6 MB, SHA-256: `d0058a6d18dcc3593e096637eb40cd10972a86a8b7f626ff65af0603f6acc346`).
3. **Data Quality & Hygiene:** Zero null or empty URLs in either dataset. 0 date parse failures in Source A.
4. **Leakage & Provenance:**
   - Within Source A, exact duplicates: 0 rows. Normalized duplicates: 413 rows (0.06%). Only 1 unique normalized URL has conflicting labels (2 affected rows).
   - PhreshPhish publisher split audit: Strictly chronological (train ends 2025-09-08, test begins 2025-09-08). 0 exact URL overlaps. 2 normalized URL overlaps. 26.8% domain overlap between publisher train and test.
   - Cross-Source (A vs B): 141 exact URL matches (138 agreed phishing, 1 agreed benign, 3 label conflicts). 13,318 overlapping registered domains (7.6% of Source B).
5. **Scheme & `www` Diagnostics (`A_diag_subset`):** Phishing URLs almost never have a `www.` prefix (2.32%) while benign URLs frequently do (57.76%). In contrast, both classes overwhelmingly use HTTPS (97.94% benign vs. 86.87% phishing).
6. **Shortcut Check (`A_diag_subset`):** URL length yields ROC-AUC of 0.3394. Neither trivial length rules nor majority baseline easily separate classes.

---

## 2. Dataset Inventory

| Dataset | Identifier / Pinned Revision | License | Rows (MEASURED) | Columns Kept | Raw Extract Path | SHA-256 Checksum |
|---|---|---|---|---|---|---|
| **Source A (PhreshPhish)** | `phreshphish/phreshphish` @ `eca603e0ecd4f698f8d4d226c088659e72681239` | CC BY 4.0 | 666,315 | `url`, `label`, `date`, `published_split` | `data/raw/phreshphish_raw.parquet` | `8819e85aec6b24720d6f76ad5f03d88a7c6508c75b6a92988aea8647a9a9f956` |
| **Source B (PhiUSIIL)** | UCI ID 967 (Archive 2024) | CC BY 4.0 | 235,795 | `URL`, `label` (flipped: 1=phishing) | `data/raw/phiusiil_raw.parquet` | `d0058a6d18dcc3593e096637eb40cd10972a86a8b7f626ff65af0603f6acc346` |

---

## 3. PhreshPhish Loading Feasibility Verification (MEASURED)

A complete footer survey across all 77 Parquet shards was executed:
- **Total Remote Dataset Size:** 36,576,373,578 bytes (~34.06 GB)
- **Compressed HTML Column Total:** 36,527,401,152 bytes (~34.02 GB, 99.87% of remote bytes)
- **Approved Columns Total (`url`, `label`, `date`):** 21,215,051 bytes (~20.23 MB)
- **Incidental Transfer & Verification Status:** 
  - *Footer Survey Bound (VERIFIED):* Total wire transfer per shard in the footer survey ranged from 1,628 to 5,273 bytes (157,935 bytes total across all 77 shards). Because the entire request for any shard was at most 5,273 bytes, incidental HTML overlap during the survey was mathematically bounded below 5,273 bytes ($\ll 1$ MB).
  - *Shard 0 Feasibility (MEASURED):* Exactly 63,875 bytes incidental overlap in 64 KB footer prefetch; zero HTML decoded/cached.
  - *Full Acquisition Bulk Download (LIMITATION / NOT INSTRUMENTED):* During Phase 3 dataset acquisition (`scripts/acquire_datasets.py`), PyArrow read approved column chunks via `fsspec` without byte-range wire logging. Wire-level overlap for shards 1–76 was not instrumented during bulk download, though all non-approved columns (including HTML) were excluded from decoded/saved Parquet. Zero HTML bytes were decoded, cached, or retained.

---

## 4. Source A Data Integrity & Quality (MEASURED)

Across all 666,315 rows of Source A:
- **Null / Empty URLs:** 0 / 0
- **Overall Class Balance:**
  - Benign: 367,989 (55.23%)
  - Phishing: 298,326 (44.77%)
- **URL Length Quantiles (unconditional):**
  - Median (p50): 48.0 chars
  - p90: 93.0 chars
  - p95: 114.0 chars
  - p99: 190.0 chars
  - Max: 25,523 chars
  - Mean: 58.2 chars
- **Character Flags:** Non-ASCII URLs: 174; Punycode domains (`xn--`): 699.
- **Date Range:** 2024-07-02 to 2025-12-16 (0 date parse failures).

---

## 5. Aggregate Temporal Summary (Source A)

Full breakdown from `results/tables/temporal_phreshphish.csv`:

| Year-Month | Total Count | Phishing Count | Benign Count | Phishing Prevalence |
|---|---|---|---|---|
| **2024-07** | 53,556 | 53,409 | 147 | 99.73% |
| **2024-08** | 99,991 | 15,345 | 84,646 | 15.35% |
| **2024-09** | 104,004 | 28,668 | 75,336 | 27.56% |
| **2024-10** | 39,086 | 24,212 | 14,874 | 61.95% |
| **2024-11** | 15,585 | 15,585 | 0 | 100.00% |
| **2024-12** | 7,868 | 7,868 | 0 | 100.00% |
| **2025-01** | 23,004 | 23,004 | 0 | 100.00% |
| **2025-02** | 9,324 | 9,324 | 0 | 100.00% |
| **2025-03** | 5,678 | 5,678 | 0 | 100.00% |
| **2025-04** | 2,800 | 2,800 | 0 | 100.00% |
| **2025-06** | 11,485 | 4,725 | 6,760 | 41.14% |
| **2025-07** | 58,372 | 13,730 | 44,642 | 23.52% |
| **2025-08** | 55,348 | 13,956 | 41,392 | 25.22% |
| **2025-09** | 43,846 | 7,501 | 36,345 | 17.11% |
| **2025-10** | 114,043 | 53,326 | 60,717 | 46.76% |
| **2025-11** | 21,308 | 19,195 | 2,113 | 90.08% |
| **2025-12** | 1,017 | 0 | 1,017 | 0.00% |

*Key Temporal Observations:*
- There is a complete collection gap in 2025-05 (0 rows).
- Several winter months (2024-11 through 2025-04) collected strictly phishing URLs (100% positive prevalence).
- High-volume balanced collections occurred in late summer / autumn 2024 (2024-08 to 2024-10) and late summer / autumn 2025 (2025-06 to 2025-10).

---

## 6. Leakage & Overlap Audit

### 6.1 Within-Source-A Leakage
- **Exact duplicate rows:** 0
- **Normalized URL duplicate rows:** 413 rows (666,086 unique URLs).
- **Label conflicts:** Exactly 1 unique URL has conflicting labels across 2 rows.
- **Registered Domain Groups:** 186,228 unique PSL domains.
  - p50: 1 URL per domain; p90: 3 URLs; p95: 6 URLs; p99: 24 URLs; Max: 19,873 (`gitbook.io`).
  - Top 5 domains: `gitbook.io` (19,873), `webflow.io` (19,692), `pages.dev` (15,481), `wikipedia.org` (15,308), `google.com` (13,559).

### 6.2 Published PhreshPhish Split Provenance
- Train rows: 498,255 (2024-07-02 to 2025-09-08)
- Test rows: 168,060 (2025-09-08 to 2025-12-16)
- **Chronological Inversion:** False. The published split is strictly chronological.
- **Exact URL overlap:** 0 rows.
- **Normalized URL overlap:** 2 rows.
- **Registered Domain overlap:** 17,471 domains (26.82% of test domains appear in train).

### 6.3 Cross-Source Overlap (Source A vs Source B)
- **Exact URL overlap:** 141 rows.
- **Normalized URL overlap:** 142 rows.
  - Agreed phishing: 138 rows.
  - Agreed benign: 1 row.
  - Label conflicts: 3 rows.
- **Domain overlap:** 13,318 registered domains (7.6% of Source B's 175,351 unique domains).

---

## 7. Diagnostics on `A_diag_subset` (Quarantined)

`A_diag_subset` was constructed strictly from eligible Source A rows (excluding publisher test split, taking the oldest 60% sorted by `date` ascending and `url` ascending):
- **Rows:** 298,953 URLs (covers 2024-07-02 through 2024-11-04).
- **Class Balance:** 41.46% phishing (123,950 phish, 175,003 benign).
  - *Composition Note:* Encompasses all 296,637 rows from July through October 2024 (including all 175,003 benign rows in publisher train), plus exactly 2,316 phishing rows drawn chronologically from early November 2024 (where prevalence is 100%) to complete the 60% allocation of publisher train.

### 7.1 Scheme and `www` Diagnostics
| Class | Total URLs | Has Scheme % | HTTPS % | WWW Prefix % |
|---|---|---|---|---|
| **Benign** | 175,003 | 98.60% | 97.94% | 57.76% |
| **Phishing** | 123,950 | 100.00% | 86.87% | **2.32%** |

*Finding:* Phishing URLs in Source A almost never contain `www.` (2.32%), whereas over half of benign URLs do (57.76%). Both classes predominantly use HTTPS.

### 7.2 Shortcut Check
- **URL Length ROC-AUC:** `0.3394` (indicates benign URLs in this subset tend to be longer than phishing URLs, but neither length nor trivial rules separate classes cleanly).
- **Trivial Separability:** False.

---

## 8. Protocol Proposals for Decision D1 and D2

### Provisional Recommendation for Decision D1 (Scheme and WWW Handling)
- The diagnostic data proves that `www` presence is heavily imbalanced between classes (57.8% in benign vs 2.3% in phishing). Including raw `www` tokens directly could allow models to exploit collection artifacts rather than lexical maliciousness.
- **Provisional Recommendation:** Strip scheme (`http://`, `https://`) and `www.` prefixes during canonicalization before computing core lexical features, but retain HTTPS and WWW presence as an isolated ablation feature set to test sensitivity in Stage 2. (Final decision formally confirmed at end of Stage 2 after inspecting `B_dev`).

### Proposed Boundaries for Decision D2 (E2 Temporal Windows & E1 Fractions)
Based on the monthly temporal distribution:
- **E1 Split Fractions (PhreshPhish Domain-Grouped):**
  - Train: 70% of domain groups
  - Validation: 15% of domain groups
  - Test: 15% of domain groups
  - Random seed: 42
- **E2 Temporal Split Boundaries (Chronological):**
  - **E2 Train Period:** Oldest 9 months: `2024-07` through `2025-03` (~350,000 rows).
  - **E2 Validation Period:** Next 4 months: `2025-04` through `2025-08` (~127,000 rows across 2025-04, 2025-06, 2025-07, 2025-08).
  - **E2 Test Period:** Newest 4 months: `2025-09` through `2025-12` (~180,000 rows).
  - *Validation against `A_diag_subset`:* `A_diag_subset` covers `2024-07-02` through `2024-11-04`, which lies **100% inside the proposed E2 Train Period** (`2024-07` through `2025-03`), guaranteeing zero diagnostic leakage into E2 validation or E2 test periods.
