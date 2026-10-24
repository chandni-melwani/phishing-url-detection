"""
preprocessing.py
================
URL canonicalization and dataset cleaning (Stage 2).

Steps applied identically to both sources:
1. Lowercase the hostname; trim leading/trailing whitespace.
2. Handle missing scheme (add 'http://' sentinel for parsing only).
3. Remove URL fragments (#...).
4. Remove exact-duplicate rows (by raw URL).
5. Remove normalized-URL duplicates (after canonicalization).
6. Report counts removed per source and class at each step.

Registered-domain parsing uses tldextract configured with no network access:
    TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)

Metadata columns retained (never fed to a model):
    source_id, date, registered_domain
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import tldextract

# Module-level extractor instance: no network access.
_extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)


def canonicalize_url(url: str) -> str:
    """Return a normalized URL string.

    Normalization steps:
    - Strip leading/trailing whitespace.
    - Lowercase the entire string (scheme and host are case-insensitive).
    - Prepend 'http://' if no scheme is present (for parsing only).
    - Remove URL fragments (the '#...' part).

    Parameters
    ----------
    url:
        Raw URL string from the dataset.

    Returns
    -------
    str
        Canonicalized URL string.
    """
    raise NotImplementedError("Implement in Stage 2")


def extract_registered_domain(url: str) -> str:
    """Return the registered domain parsed with the bundled PSL snapshot.

    Uses the module-level _extractor instance which never makes network calls.

    Parameters
    ----------
    url:
        Canonicalized URL string.

    Returns
    -------
    str
        Registered domain (e.g. 'example.co.uk'), or empty string if
        parsing fails.
    """
    raise NotImplementedError("Implement in Stage 2")


def clean_dataframe(
    df: pd.DataFrame,
    url_col: str,
    label_col: str,
    source_id: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Apply canonicalization and deduplication to one source dataframe.

    Parameters
    ----------
    df:
        Raw dataframe from data_loader.
    url_col:
        Name of the URL column.
    label_col:
        Name of the binary label column (1 = phishing).
    source_id:
        Short identifier added as a 'source_id' metadata column.
    output_dir:
        Directory to write a cleaning report (rows removed per step).

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with columns:
        url (raw), url_normalized, label, source_id, date (if present),
        registered_domain.
    """
    raise NotImplementedError("Implement in Stage 2")


def flip_labels(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Flip PhiUSIIL labels so that 1 = phishing throughout the project.

    PhiUSIIL convention: 1 = legitimate, 0 = phishing.
    Project convention:  1 = phishing, 0 = legitimate.

    Parameters
    ----------
    df:
        PhiUSIIL dataframe before flipping.
    label_col:
        Name of the label column.

    Returns
    -------
    pd.DataFrame
        DataFrame with the label column flipped.
    """
    raise NotImplementedError("Implement in Stage 2")


if __name__ == "__main__":
    pass
