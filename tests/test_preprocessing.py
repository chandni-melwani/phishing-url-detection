"""
test_preprocessing.py
=====================
Unit tests for src/preprocessing.py (Stage 2).

Test coverage:
- URL canonicalization (whitespace, fragments, lowercasing, missing scheme sentinel)
- Scheme and www stripping per Decision D1 Option A
- Scheme, https, and www indicator extraction for metadata/ablation
- PSL registered-domain extraction with bundled snapshot (no network)
- Edge cases: IPs, explicit ports, punycode, subdomains, query strings, empty strings
- Deterministic deduplication and label-conflict purging
"""

import pandas as pd
import pytest

from src.preprocessing import (
    canonicalize_url,
    clean_dataframe,
    extract_registered_domain,
    extract_url_flags,
)


def test_canonicalize_url_basic():
    # Whitespace and fragment removal
    assert canonicalize_url("  https://EXAMPLE.com/path#fragment  ") == "example.com/path"
    # Scheme stripping
    assert canonicalize_url("http://example.com/") == "example.com/"
    # www stripping
    assert canonicalize_url("http://www.example.com/login") == "example.com/login"
    assert canonicalize_url("https://www.example.co.uk/page?q=test") == "example.co.uk/page?q=test"
    # Scheme-less URL
    assert canonicalize_url("www.example.org/test") == "example.org/test"
    assert canonicalize_url("example.org/test") == "example.org/test"


def test_canonicalize_url_edge_cases():
    # IP address host
    assert canonicalize_url("http://192.168.1.1:8080/admin") == "192.168.1.1:8080/admin"
    # Explicit port on domain
    assert canonicalize_url("https://example.com:8443/api") == "example.com:8443/api"
    # Punycode domain
    assert canonicalize_url("http://xn--bcher-kva.ch/books") == "xn--bcher-kva.ch/books"
    # Deep subdomains with www
    assert canonicalize_url("http://www.sub.example.com/path") == "sub.example.com/path"
    assert canonicalize_url("http://sub.www.example.com/path") == "sub.www.example.com/path"
    # Empty or malformed input
    assert canonicalize_url("") == ""
    assert canonicalize_url(None) == ""
    assert canonicalize_url("   ") == ""


def test_extract_url_flags():
    # HTTPS and WWW
    flags1 = extract_url_flags("https://www.google.com/search")
    assert flags1 == {"has_scheme": True, "is_https": True, "has_www": True}

    # HTTP without WWW
    flags2 = extract_url_flags("http://phishingsite.com/login")
    assert flags2 == {"has_scheme": True, "is_https": False, "has_www": False}

    # Scheme-less with WWW
    flags3 = extract_url_flags("www.amazon.com")
    assert flags3 == {"has_scheme": False, "is_https": False, "has_www": True}

    # Scheme-less without WWW
    flags4 = extract_url_flags("example.org/index.html")
    assert flags4 == {"has_scheme": False, "is_https": False, "has_www": False}


def test_extract_registered_domain():
    # Standard gTLD
    assert extract_registered_domain("https://www.google.com/search") == "google.com"
    # Multi-part public suffix (.co.uk)
    assert extract_registered_domain("http://sub.example.co.uk/login") == "example.co.uk"
    # Domain with subdomains (pages.dev)
    assert extract_registered_domain("https://test.pages.dev/phish") == "pages.dev"
    # IP address (no registered domain)
    assert extract_registered_domain("http://192.168.1.1/index.html") == ""
    # Scheme-less input
    assert extract_registered_domain("subdomain.example.org") == "example.org"
    # Empty string
    assert extract_registered_domain("") == ""


def test_clean_dataframe_deduplication_and_conflicts():
    raw_data = pd.DataFrame({
        "url": [
            "http://example.com/login",
            "http://example.com/login",       # exact duplicate
            "https://www.example.com/login",  # normalized duplicate (same canonical: example.com/login)
            "http://conflict.com/test",       # label conflict row 1 (phish)
            "https://conflict.com/test",      # label conflict row 2 (benign -> should drop both!)
            "http://clean.com/home",
        ],
        "label": [1, 1, 1, 1, 0, 0],
    })

    clean_df, stats = clean_dataframe(
        raw_data,
        url_col="url",
        label_col="label",
        source_id="test_source",
    )

    # Expected remaining rows:
    # - "example.com/login" (1 row retained)
    # - "conflict.com/test" (both dropped due to conflict)
    # - "clean.com/home" (1 row retained)
    # Total clean rows = 2
    assert len(clean_df) == 2
    assert stats["total_raw_rows"] == 6
    assert stats["exact_duplicates_removed"] == 1
    assert stats["label_conflict_unique_urls"] == 1
    assert stats["label_conflict_rows_removed"] == 2
    assert stats["normalized_duplicates_removed"] == 1
    assert stats["final_clean_rows"] == 2
    assert set(clean_df["url_canonical"]) == {"example.com/login", "clean.com/home"}
