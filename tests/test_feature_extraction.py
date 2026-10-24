"""
test_feature_extraction.py
==========================
Unit tests for src/feature_extraction.py (Stage 3).

Comprehensive test coverage:
1. Standard HTTP and HTTPS URLs
2. URLs without a scheme
3. IP address hosts (IPv4, with and without port)
4. Punycode / Internationalized domain names (IDN)
5. Complex URLs with subdomains, explicit ports, query strings, and fragments
6. Known URL shorteners
7. Suspicious keywords in host, path, and query
8. Extremely long URLs (> 2,000 characters)
9. Malformed and edge cases: empty strings, whitespace, None, pure path
10. Vectorized batch extraction consistency
"""

import pandas as pd
import pytest

from src.feature_extraction import (
    calculate_entropy,
    extract_features,
    extract_features_batch,
    get_feature_names,
    load_feature_config,
)


@pytest.fixture
def config():
    return load_feature_config()


def test_feature_names_count(config):
    names = get_feature_names(config)
    assert len(names) == 28
    assert "url_length" in names
    assert "tld_category" in names
    assert "host_entropy" in names
    assert "suspicious_keyword_count" in names


def test_standard_url(config):
    url = "https://www.paypal.com/signin?locale=en_US"
    feats = extract_features(url, config)

    assert feats["url_length"] == len(url)
    assert feats["host_length"] == len("www.paypal.com")
    assert feats["path_length"] == len("/signin")
    assert feats["query_length"] == len("locale=en_US")
    assert feats["tld_category"] == "com"
    assert feats["host_is_ip"] == 0
    assert feats["punycode_present"] == 0
    assert feats["has_port"] == 0
    assert feats["path_depth"] == 1
    assert feats["query_param_count"] == 1
    assert feats["suspicious_keyword_count"] >= 1  # 'signin'
    assert feats["double_slash_path"] == 0
    assert 0.0 < feats["letter_ratio"] <= 1.0


def test_url_without_scheme(config):
    url = "secure-banking.co.uk/account/update.php?id=123"
    feats = extract_features(url, config)

    assert feats["host_length"] == len("secure-banking.co.uk")
    assert feats["tld_category"] == "co.uk"
    assert feats["subdomain_count"] == 0
    assert feats["hyphen_count_host"] == 1
    assert feats["path_depth"] == 2  # account, update.php
    assert feats["query_param_count"] == 1
    assert feats["digit_count"] == 3  # 123
    assert feats["longest_digit_run"] == 3
    # Keywords: 'secure', 'bank', 'account', 'update'
    assert feats["suspicious_keyword_count"] >= 3


def test_ip_address_host(config):
    # Standard IPv4
    feats1 = extract_features("http://192.168.1.1/admin/login", config)
    assert feats1["host_is_ip"] == 1
    assert feats1["has_port"] == 0
    assert feats1["tld_category"] in ("other", "none")

    # IPv4 with explicit port
    feats2 = extract_features("http://10.0.0.1:8080/dashboard", config)
    assert feats2["host_is_ip"] == 1
    assert feats2["has_port"] == 1
    assert feats2["path_depth"] == 1


def test_punycode_domain(config):
    url = "http://xn--bcher-kva.ch/order/verify"
    feats = extract_features(url, config)

    assert feats["punycode_present"] == 1
    assert feats["suspicious_keyword_count"] >= 1  # 'verify'
    assert feats["host_is_ip"] == 0


def test_url_shorteners(config):
    # Shortener host directly
    feats_bitly = extract_features("https://bit.ly/3x8aBc", config)
    assert feats_bitly["is_url_shortener"] == 1

    feats_tinyurl = extract_features("http://tinyurl.com/xyz123", config)
    assert feats_tinyurl["is_url_shortener"] == 1

    # Regular non-shortener
    feats_normal = extract_features("https://github.com/project", config)
    assert feats_normal["is_url_shortener"] == 0


def test_double_slash_in_path(config):
    url = "https://example.com/redirect//http://evil.com"
    feats = extract_features(url, config)
    assert feats["double_slash_path"] == 1

    clean_url = "https://example.com/redirect/http/evil.com"
    assert extract_features(clean_url, config)["double_slash_path"] == 0


def test_entropy_calculation():
    # Empty string
    assert calculate_entropy("") == 0.0
    # Single repeating character (zero uncertainty)
    assert calculate_entropy("aaaaaaa") == 0.0
    # Equal distribution of two characters (entropy = 1.0)
    assert calculate_entropy("abababab") == 1.0
    # High entropy random string
    h_rand = calculate_entropy("x8q9z2w1p4m7")
    h_plain = calculate_entropy("google")
    assert h_rand > h_plain


def test_very_long_url(config):
    long_query = "param=" + "a" * 3000
    long_url = f"https://example.com/path?{long_query}"
    feats = extract_features(long_url, config)

    assert feats["url_length"] > 3000
    assert feats["path_depth"] == 1
    assert feats["query_param_count"] == 1


def test_malformed_and_empty_urls(config):
    # Empty string
    empty_feats = extract_features("", config)
    assert empty_feats["url_length"] == 0
    assert empty_feats["host_length"] == 0
    assert empty_feats["host_entropy"] == 0.0

    # Whitespace only
    ws_feats = extract_features("   ", config)
    assert ws_feats["url_length"] == 0

    # None input
    none_feats = extract_features(None, config)
    assert none_feats["url_length"] == 0


def test_batch_feature_extraction(config):
    urls = [
        "https://example.com/login",
        "http://192.168.0.1:8000/test",
        "bit.ly/my-link",
    ]
    df_batch = extract_features_batch(urls, config)

    assert isinstance(df_batch, pd.DataFrame)
    assert len(df_batch) == 3
    assert len(df_batch.columns) == 28
    assert df_batch["url_length"].iloc[0] == len(urls[0])
    assert df_batch["host_is_ip"].iloc[1] == 1
    assert df_batch["is_url_shortener"].iloc[2] == 1
    # Check no missing values
    assert df_batch.isna().sum().sum() == 0
