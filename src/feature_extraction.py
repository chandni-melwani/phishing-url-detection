"""
feature_extraction.py
=====================
Deterministic, URL-string-only feature extractor (Stage 3).

All ~25-30 features are computed from the URL string alone.
No network calls, no DNS lookups, no WHOIS, no HTTP requests,
no page content. This module is the single source of truth for
feature computation used in training, evaluation, and the website.

Feature groups (per AGENTS.md §4):
- Length:     url_length, host_length, path_length, query_length
- Host structure: subdomain_count, dot_count, hyphen_count_host,
                  hyphen_count_total, host_is_ip, punycode_present,
                  has_port, tld_category, host_entropy
- Characters: at_count, question_count, equals_count, ampersand_count,
              percent_count, slash_count, digit_count, digit_ratio,
              letter_ratio, longest_digit_run
- Structure:  path_depth, query_param_count, double_slash_in_path
- Patterns:   is_url_shortener, suspicious_keyword_count

Scheme-dependent features (https_flag, www_flag) are excluded until
decision D1 is resolved. See config/features.yaml: scheme_features_enabled.

tldextract is used with no network access:
    TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tldextract

# Module-level extractor: no network access.
_extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)


def extract_features(url: str, config: dict[str, Any]) -> dict[str, float | int | str]:
    """Extract all URL features from a single URL string.

    Parameters
    ----------
    url:
        Raw or canonicalized URL string.
        Must be treated as an inert string — never fetched or resolved.
    config:
        Feature configuration loaded from config/features.yaml.

    Returns
    -------
    dict
        Feature name → value mapping. All values are numeric except
        'tld_category' (string, one-hot encoded downstream).
    """
    raise NotImplementedError("Implement in Stage 3")


def extract_features_batch(
    urls: pd.Series,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Extract features for a batch of URLs.

    Parameters
    ----------
    urls:
        Series of URL strings.
    config:
        Feature configuration loaded from config/features.yaml.

    Returns
    -------
    pd.DataFrame
        One row per URL, one column per feature.
    """
    raise NotImplementedError("Implement in Stage 3")


def get_feature_names(config: dict[str, Any]) -> list[str]:
    """Return the ordered list of feature names given the current config.

    Parameters
    ----------
    config:
        Feature configuration loaded from config/features.yaml.

    Returns
    -------
    list[str]
        Feature names in the order produced by extract_features().
    """
    raise NotImplementedError("Implement in Stage 3")


if __name__ == "__main__":
    pass
