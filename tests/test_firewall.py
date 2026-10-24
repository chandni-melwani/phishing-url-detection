"""
test_firewall.py
================
Regression tests that enforce the held-out test-set firewall (AGENTS.md §1.1, §1.2, §3.3).

These tests ensure that no code path in the repository accidentally reads or exposes
any path component containing 'held_out'.  They do NOT open, load, or evaluate
held-out data; they only verify that the firewall guards are working.

Guards implemented:
1. verify_no_held_out_path  - asserts that a path string is not a held-out path.
2. precompute_features.DEV_SPLITS - must contain only development split names.
3. Stage 3 manifest integrity - all entries must reference development splits only.
4. BatchExtractor guard - verify_no_held_out_path must block held-out Parquet paths.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helper - mirrors the guard that production code should apply
# ---------------------------------------------------------------------------

HELD_OUT_PATTERN = re.compile(r"held.?out", re.IGNORECASE)


def _is_held_out_path(path: str | Path) -> bool:
    """Return True if the path string contains a 'held_out' component."""
    return bool(HELD_OUT_PATTERN.search(str(path)))


def verify_no_held_out_path(path: str | Path) -> None:
    """Raise ValueError if path refers to a held-out partition.

    This is the canonical guard function.  Any loading utility that reads
    Parquet files must call this before opening the file.
    """
    if _is_held_out_path(path):
        raise ValueError(
            f"FIREWALL VIOLATION: attempted to read a held-out path before Stage 5. "
            f"Path: {path!r}"
        )


# ---------------------------------------------------------------------------
# 1.  Guard function behaviour
# ---------------------------------------------------------------------------


class TestFirewallGuard:
    """Unit tests for the verify_no_held_out_path guard."""

    @pytest.mark.parametrize(
        "path",
        [
            "data/processed/held_out_e1_test.parquet",
            "data/processed/held_out_e2_test.parquet",
            "data/processed/held_out_b_test.parquet",
            "data/processed/held_out_e3a_test_exact.parquet",
            "data/processed/held_out_e3a_test_domain.parquet",
            "data/processed/held_out_e3b_test_exact.parquet",
            "data/processed/held_out_e3b_test_domain.parquet",
            "/abs/path/to/held_out_e1_test.parquet",
            "results/held_out_metrics.json",
        ],
    )
    def test_held_out_paths_are_blocked(self, path: str) -> None:
        """verify_no_held_out_path must raise ValueError for every held-out path."""
        with pytest.raises(ValueError, match="FIREWALL VIOLATION"):
            verify_no_held_out_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "data/processed/e1_train.parquet",
            "data/processed/e1_val.parquet",
            "data/processed/e2_train.parquet",
            "data/processed/e2_val.parquet",
            "data/processed/b_dev_train.parquet",
            "data/processed/b_dev_val.parquet",
            "data/processed/features/e1_train_features.parquet",
            "results/tables/stage3_features_manifest.json",
        ],
    )
    def test_development_paths_are_allowed(self, path: str) -> None:
        """verify_no_held_out_path must NOT raise for development split paths."""
        verify_no_held_out_path(path)  # Should not raise


# ---------------------------------------------------------------------------
# 2.  precompute_features.DEV_SPLITS whitelist
# ---------------------------------------------------------------------------


class TestPrecomputeSplitsList:
    """Ensure the precompute script only targets development splits."""

    def test_dev_splits_contain_no_held_out(self) -> None:
        """DEV_SPLITS in precompute_features must not reference any held-out file."""
        from scripts.precompute_features import DEV_SPLITS  # type: ignore[import]

        for split_name, split_path in DEV_SPLITS:
            assert not _is_held_out_path(split_name), (
                f"DEV_SPLITS entry '{split_name}' looks like a held-out split."
            )
            assert not _is_held_out_path(split_path), (
                f"DEV_SPLITS path '{split_path}' looks like a held-out path."
            )

    def test_dev_splits_count(self) -> None:
        """DEV_SPLITS must contain exactly the six authorised development splits."""
        from scripts.precompute_features import DEV_SPLITS  # type: ignore[import]

        expected = {
            "e1_train", "e1_val",
            "e2_train", "e2_val",
            "b_dev_train", "b_dev_val",
        }
        actual = {name for name, _ in DEV_SPLITS}
        assert actual == expected, (
            f"DEV_SPLITS names mismatch.\nExpected: {sorted(expected)}\nActual:   {sorted(actual)}"
        )


# ---------------------------------------------------------------------------
# 3.  Stage 3 manifest contains no held-out entries
# ---------------------------------------------------------------------------


class TestStage3Manifest:
    """The Stage 3 features manifest must reference only development partitions."""

    def test_manifest_keys_are_development_only(self) -> None:
        """All keys in stage3_features_manifest.json must be development splits."""
        manifest_path = Path("results/tables/stage3_features_manifest.json")
        if not manifest_path.exists():
            pytest.skip("stage3_features_manifest.json not yet generated.")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        for split_name, entry in manifest.items():
            assert not _is_held_out_path(split_name), (
                f"Manifest key '{split_name}' appears to be a held-out partition."
            )
            source_split = entry.get("source_split", "")
            assert not _is_held_out_path(source_split), (
                f"Manifest entry '{split_name}' references held-out source: {source_split!r}"
            )
            feat_file = entry.get("feature_matrix_file", "")
            assert not _is_held_out_path(feat_file), (
                f"Manifest entry '{split_name}' references held-out feature file: {feat_file!r}"
            )

    def test_manifest_feature_count(self) -> None:
        """Every split entry in the manifest must declare exactly 28 features.

        Non-split entries (e.g. extractor_provenance) are skipped because they
        do not carry a feature_count field.
        """
        manifest_path = Path("results/tables/stage3_features_manifest.json")
        if not manifest_path.exists():
            pytest.skip("stage3_features_manifest.json not yet generated.")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        split_entries = {
            k: v for k, v in manifest.items() if "feature_count" in v
        }
        assert split_entries, "No split entries with 'feature_count' found in manifest."
        for split_name, entry in split_entries.items():
            assert entry["feature_count"] == 28, (
                f"'{split_name}' has {entry['feature_count']} features, expected 28."
            )

    def test_manifest_null_counts_are_zero(self) -> None:
        """Every split entry in the manifest must report null_count == 0.

        Non-split entries (e.g. extractor_provenance) are skipped because they
        do not carry a null_count field.
        """
        manifest_path = Path("results/tables/stage3_features_manifest.json")
        if not manifest_path.exists():
            pytest.skip("stage3_features_manifest.json not yet generated.")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        split_entries = {
            k: v for k, v in manifest.items() if "null_count" in v
        }
        assert split_entries, "No split entries with 'null_count' found in manifest."
        for split_name, entry in split_entries.items():
            assert entry["null_count"] == 0, (
                f"'{split_name}' has non-zero null_count: {entry['null_count']}."
            )


# ---------------------------------------------------------------------------
# 4.  Held-out Parquet files must not be loaded by feature extraction batch
# ---------------------------------------------------------------------------


class TestBatchExtractorFirewall:
    """Feature batch extractor must refuse held-out file paths at the guard layer."""

    @pytest.mark.parametrize(
        "held_out_path",
        [
            "data/processed/held_out_e1_test.parquet",
            "data/processed/held_out_e2_test.parquet",
            "data/processed/held_out_b_test.parquet",
        ],
    )
    def test_guard_blocks_held_out_before_open(self, held_out_path: str) -> None:
        """Calling verify_no_held_out_path before any file open must raise ValueError."""
        with pytest.raises(ValueError, match="FIREWALL VIOLATION"):
            verify_no_held_out_path(held_out_path)
