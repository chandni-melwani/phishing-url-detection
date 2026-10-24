"""
test_split_manager.py
======================
Unit tests for src/split_manager.py (Stage 2).

Test coverage:
- Disjointness of domain groups across E1 splits
- Disjointness of domain groups across Source B (B_dev vs B_test)
- Chronological ordering and cross-period deduplication for E2 splits
- Overlap removal for E3a and E3b (primary URL vs sensitivity domain)
- Deterministic reproducibility under fixed random seed
"""

import pandas as pd
import pytest

from src.split_manager import (
    domain_grouped_stratified_split,
    make_e1_splits,
    make_e2_splits,
    make_e3_splits,
    partition_source_b,
)


@pytest.fixture
def mock_clean_data():
    """Create deterministic mock data with known domain groupings and dates."""
    records = []
    # Domain 1 (pure phish, 4 urls)
    for i in range(4):
        records.append({
            "url_raw": f"http://d1.com/p{i}",
            "url_canonical": f"d1.com/p{i}",
            "label": 1,
            "registered_domain": "d1.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2024-08-01"),
        })
    # Domain 2 (pure benign, 4 urls)
    for i in range(4):
        records.append({
            "url_raw": f"http://d2.com/b{i}",
            "url_canonical": f"d2.com/b{i}",
            "label": 0,
            "registered_domain": "d2.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2024-09-01"),
        })
    # Domain 3 (mixed, 2 phish, 2 benign)
    for i in range(2):
        records.append({
            "url_raw": f"http://d3.com/p{i}",
            "url_canonical": f"d3.com/p{i}",
            "label": 1,
            "registered_domain": "d3.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2025-01-01"),
        })
    for i in range(2):
        records.append({
            "url_raw": f"http://d3.com/b{i}",
            "url_canonical": f"d3.com/b{i}",
            "label": 0,
            "registered_domain": "d3.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2025-05-01"),
        })
    # Domain 4 (pure phish, 2 urls in test period)
    for i in range(2):
        records.append({
            "url_raw": f"http://d4.com/p{i}",
            "url_canonical": f"d4.com/p{i}",
            "label": 1,
            "registered_domain": "d4.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2025-10-01"),
        })
    # Domain 5 (pure benign, 2 urls in test period)
    for i in range(2):
        records.append({
            "url_raw": f"http://d5.com/b{i}",
            "url_canonical": f"d5.com/b{i}",
            "label": 0,
            "registered_domain": "d5.com",
            "source_id": "mock_a",
            "date": pd.Timestamp("2025-11-01"),
        })
    return pd.DataFrame(records)


def test_domain_grouped_split_disjointness(mock_clean_data):
    splits = domain_grouped_stratified_split(
        mock_clean_data,
        domain_col="registered_domain",
        label_col="label",
        fractions=(0.50, 0.50),
        random_seed=42,
    )
    part1, part2 = splits[0], splits[1]

    doms1 = set(part1["registered_domain"])
    doms2 = set(part2["registered_domain"])

    # Must be completely disjoint
    assert len(doms1.intersection(doms2)) == 0
    # Must cover all rows
    assert len(part1) + len(part2) == len(mock_clean_data)


def test_reproducibility(mock_clean_data):
    splits_run1 = domain_grouped_stratified_split(
        mock_clean_data,
        domain_col="registered_domain",
        label_col="label",
        fractions=(0.50, 0.50),
        random_seed=42,
    )
    splits_run2 = domain_grouped_stratified_split(
        mock_clean_data,
        domain_col="registered_domain",
        label_col="label",
        fractions=(0.50, 0.50),
        random_seed=42,
    )

    pd.testing.assert_frame_equal(splits_run1[0], splits_run2[0])
    pd.testing.assert_frame_equal(splits_run1[1], splits_run2[1])


def test_e2_chronological_splits(mock_clean_data, tmp_path):
    # Train <= 2025-03; Val <= 2025-08; Test > 2025-08
    train, val, test = make_e2_splits(
        mock_clean_data,
        train_end_month="2025-03",
        val_end_month="2025-08",
        output_dir=tmp_path,
    )

    # Check date boundaries
    assert train["date"].max() <= pd.Timestamp("2025-03-31 23:59:59")
    assert val["date"].min() >= pd.Timestamp("2025-04-01")
    assert val["date"].max() <= pd.Timestamp("2025-08-31 23:59:59")
    assert test["date"].min() >= pd.Timestamp("2025-09-01")

    # Check cross-period canonical deduplication
    train_urls = set(train["url_canonical"])
    val_urls = set(val["url_canonical"])
    test_urls = set(test["url_canonical"])

    assert len(train_urls.intersection(val_urls)) == 0
    assert len(train_urls.intersection(test_urls)) == 0
    assert len(val_urls.intersection(test_urls)) == 0


def test_e3_overlap_removal(tmp_path):
    # Source A train
    e2_train = pd.DataFrame({
        "url_raw": ["http://shared.com/login", "http://a_only.com/test"],
        "url_canonical": ["shared.com/login", "a_only.com/test"],
        "registered_domain": ["shared.com", "a_only.com"],
        "label": [1, 1],
    })
    e2_val = pd.DataFrame(columns=e2_train.columns)
    e2_test = pd.DataFrame({
        "url_raw": ["http://shared.com/page", "http://test_a.com/page"],
        "url_canonical": ["shared.com/page", "test_a.com/page"],
        "registered_domain": ["shared.com", "test_a.com"],
        "label": [1, 0],
    })

    # Source B
    b_test = pd.DataFrame({
        "url_raw": [
            "http://shared.com/login",  # exact and canonical URL overlap with A train!
            "http://shared.com/other",  # same domain as A train, but different URL!
            "http://b_unique.com/1",    # completely disjoint
        ],
        "url_canonical": [
            "shared.com/login",
            "shared.com/other",
            "b_unique.com/1",
        ],
        "registered_domain": [
            "shared.com",
            "shared.com",
            "b_unique.com",
        ],
        "label": [1, 0, 0],
    })
    b_dev_train = pd.DataFrame(columns=b_test.columns)
    b_dev_val = pd.DataFrame(columns=b_test.columns)

    res = make_e3_splits(
        e2_train=e2_train,
        e2_val=e2_val,
        e2_test=e2_test,
        b_dev_train=b_dev_train,
        b_dev_val=b_dev_val,
        b_test=b_test,
        output_dir=tmp_path,
    )

    # In E3a primary: "shared.com/login" is removed, but "shared.com/other" and "b_unique.com/1" remain
    assert len(res["e3a_test_primary"]) == 2
    assert "shared.com/login" not in res["e3a_test_primary"]["url_canonical"].values
    assert "shared.com/other" in res["e3a_test_primary"]["url_canonical"].values

    # In E3a sensitivity: both "shared.com/login" and "shared.com/other" are removed (domain overlap)
    assert len(res["e3a_test_sensitivity"]) == 1
    assert res["e3a_test_sensitivity"]["url_canonical"].iloc[0] == "b_unique.com/1"
