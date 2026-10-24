"""
feature_extraction.py
=====================
Deterministic, URL-string-only feature extractor (Stage 3).

Conforms strictly to AGENTS.md §4:
- 28 deterministic features derived exclusively from the URL string.
- Zero network requests, zero DNS lookups, zero WHOIS, zero HTTP calls.
- Purely lexical and structural properties.
- PSL registered domain and TLD extracted with bundled snapshot of tldextract.
- Config-driven (config/features.yaml) for known shorteners, keywords, and top TLDs.
- Single-URL extractor for live inference / web app; vectorized batch extractor for datasets.
"""

from __future__ import annotations

import collections
import math
import re
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import tldextract
import yaml

# Module-level tldextract with bundled snapshot, no network calls
_extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)

# Default configuration fallback
DEFAULT_CONFIG = {
    "tld_top_n": 20,
    "top_tlds": [
        "com", "io", "dev", "org", "app", "gov", "shop", "co.uk", "net", "link",
        "edu", "com.au", "top", "site", "info", "it", "cfd", "click", "com.br", "xyz"
    ],
    "scheme_features_enabled": False,
    "url_shorteners": [
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
        "buff.ly", "ift.tt", "dlvr.it", "tiny.cc"
    ],
    "suspicious_keywords": [
        "login", "verify", "secure", "account", "update", "signin", "bank", "confirm"
    ],
}

# Precompiled regexes
RE_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
RE_IPV4 = re.compile(r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$")
RE_DIGIT_RUNS = re.compile(r"\d+")


def load_feature_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load feature configuration from YAML file or return defaults."""
    if config_path is None:
        config_path = Path("config/features.yaml")
    else:
        config_path = Path(config_path)

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
            # Merge with defaults
            merged = DEFAULT_CONFIG.copy()
            merged.update(cfg)
            return merged
    return DEFAULT_CONFIG.copy()


def calculate_entropy(text: str) -> float:
    """Calculate Shannon entropy of a string."""
    if not text:
        return 0.0
    length = len(text)
    counts = collections.Counter(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 4)


def parse_url_components(url: str) -> tuple[str, str, str, str, str]:
    """Decompose URL string into (host, port, path, query, full_clean_url).

    Handles scheme-less URLs deterministically.
    """
    if not isinstance(url, str):
        return "", "", "", "", ""

    u = url.strip()
    if not u:
        return "", "", "", "", ""

    # Strip fragments
    u_no_frag = re.sub(r"#.*$", "", u)

    # Prepend scheme sentinel if missing so urlsplit parses host vs path correctly
    if not RE_SCHEME.match(u_no_frag):
        u_parse = "http://" + u_no_frag
    else:
        u_parse = u_no_frag

    try:
        parsed = urllib.parse.urlsplit(u_parse)
        host = parsed.hostname.lower() if parsed.hostname else ""
        port = str(parsed.port) if parsed.port is not None else ""
        path = parsed.path
        query = parsed.query
    except Exception:
        host = ""
        port = ""
        path = ""
        query = ""

    return host, port, path, query, u_no_frag


def extract_features(url: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract all 28 deterministic features from a single URL string.

    Parameters
    ----------
    url:
        URL string (raw or canonicalized).
    config:
        Optional feature config dictionary.

    Returns
    -------
    dict
        Feature name -> value mapping.
    """
    if config is None:
        config = DEFAULT_CONFIG

    top_tlds = set(config.get("top_tlds", DEFAULT_CONFIG["top_tlds"]))
    shorteners = set(config.get("url_shorteners", DEFAULT_CONFIG["url_shorteners"]))
    keywords = config.get("suspicious_keywords", DEFAULT_CONFIG["suspicious_keywords"])

    host, port, path, query, clean_url = parse_url_components(url)
    url_len = len(clean_url)
    host_len = len(host)
    path_len = len(path)
    query_len = len(query)

    # 1. Length features
    feat_url_length = url_len
    feat_host_length = host_len
    feat_path_length = path_len
    feat_query_length = query_len

    # 2. Host structure
    # Registered domain and subdomain parsing via bundled PSL
    ext = _extractor(host) if host else None
    tld_str = ext.suffix.lower() if ext and ext.suffix else ""
    subdomain_str = ext.subdomain if ext and ext.subdomain else ""
    subdomain_count = len([s for s in subdomain_str.split(".") if s]) if subdomain_str else 0

    dot_count = clean_url.count(".")
    hyphen_count_host = host.count("-")
    hyphen_count_total = clean_url.count("-")
    
    # Host is IP
    host_is_ip = 1 if (host and bool(RE_IPV4.match(host) or ":" in host)) else 0
    punycode_present = 1 if "xn--" in host else 0
    has_port = 1 if port else 0
    tld_category = tld_str if tld_str in top_tlds else ("none" if not tld_str else "other")
    host_entropy = calculate_entropy(host)

    # 3. Characters
    at_count = clean_url.count("@")
    question_count = clean_url.count("?")
    equals_count = clean_url.count("=")
    ampersand_count = clean_url.count("&")
    percent_count = clean_url.count("%")
    slash_count = clean_url.count("/")

    # Digit and letter statistics
    digits_in_url = sum(c.isdigit() for c in clean_url)
    letters_in_url = sum(c.isalpha() for c in clean_url)
    digit_ratio = round(digits_in_url / url_len, 4) if url_len > 0 else 0.0
    letter_ratio = round(letters_in_url / url_len, 4) if url_len > 0 else 0.0

    digit_runs = RE_DIGIT_RUNS.findall(clean_url)
    longest_digit_run = max((len(r) for r in digit_runs), default=0)

    # 4. Structure
    path_segments = [seg for seg in path.split("/") if seg]
    path_depth = len(path_segments)
    
    # Query parameters
    if query:
        query_params = [p for p in query.split("&") if p]
        query_param_count = len(query_params)
    else:
        query_param_count = 0

    double_slash_path = 1 if "//" in path else 0

    # 5. Patterns
    # Known shortener
    is_url_shortener = 1 if (host in shorteners or (ext and ext.registered_domain in shorteners)) else 0

    # Suspicious keywords (search in lowercase URL)
    url_lower = clean_url.lower()
    suspicious_keyword_count = sum(url_lower.count(kw) for kw in keywords)

    return {
        # Group 1: Length (4)
        "url_length": feat_url_length,
        "host_length": feat_host_length,
        "path_length": feat_path_length,
        "query_length": feat_query_length,
        # Group 2: Host Structure (9)
        "subdomain_count": subdomain_count,
        "dot_count": dot_count,
        "hyphen_count_host": hyphen_count_host,
        "hyphen_count_total": hyphen_count_total,
        "host_is_ip": host_is_ip,
        "punycode_present": punycode_present,
        "has_port": has_port,
        "tld_category": tld_category,
        "host_entropy": host_entropy,
        # Group 3: Characters (10)
        "at_count": at_count,
        "question_count": question_count,
        "equals_count": equals_count,
        "ampersand_count": ampersand_count,
        "percent_count": percent_count,
        "slash_count": slash_count,
        "digit_count": digits_in_url,
        "digit_ratio": digit_ratio,
        "letter_ratio": letter_ratio,
        "longest_digit_run": longest_digit_run,
        # Group 4: Structure (3)
        "path_depth": path_depth,
        "query_param_count": query_param_count,
        "double_slash_path": double_slash_path,
        # Group 5: Patterns (2)
        "is_url_shortener": is_url_shortener,
        "suspicious_keyword_count": suspicious_keyword_count,
    }


def get_feature_names(config: dict[str, Any] | None = None) -> list[str]:
    """Return the exact ordered list of feature names produced by extract_features."""
    dummy_feats = extract_features("http://example.com", config=config)
    return list(dummy_feats.keys())


def extract_features_batch(
    urls: pd.Series | list[str],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Extract features for a collection of URLs and return a DataFrame.

    Parameters
    ----------
    urls:
        Iterable of URL strings.
    config:
        Optional feature configuration dictionary.

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per input URL and 28 feature columns.
    """
    if config is None:
        config = load_feature_config()

    features_list = [extract_features(u, config=config) for u in urls]
    df_features = pd.DataFrame(features_list)
    return df_features
