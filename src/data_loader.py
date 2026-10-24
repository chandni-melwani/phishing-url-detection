"""
data_loader.py
==============
Loads raw datasets (PhreshPhish and PhiUSIIL) from their respective sources.

Network-safety contract
-----------------------
- This module may contact Hugging Face and UCI ONLY during the approved
  Stage 1 data-audit run, after the user has approved any download
  larger than 500 MB or any job expected to take more than 15 minutes.
- It must never fetch, open, resolve, or render any URL that appears
  inside the dataset rows.
- It is NOT imported by the feature extractor, model pipeline, or website.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def load_phreshphish(
    revision: str,
    raw_dir: Path,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load PhreshPhish from Hugging Face and retain only the specified columns.

    Parameters
    ----------
    revision:
        Exact commit hash pinned in config/data.yaml.
    raw_dir:
        Directory in which to cache the downloaded dataset.
    columns:
        Columns to keep. Defaults to ['url', 'label', 'date'].
        The HTML column must never be retained.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with only the requested columns.
    """
    raise NotImplementedError("Implement in Stage 1")


def load_phiusiil(
    dataset_id: int,
    raw_dir: Path,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load PhiUSIIL from the UCI ML Repository.

    Parameters
    ----------
    dataset_id:
        UCI dataset identifier (967).
    raw_dir:
        Directory in which to cache the downloaded dataset.
    columns:
        Columns to keep. Defaults to ['URL', 'label'].

    Returns
    -------
    pd.DataFrame
        Raw dataframe with only the requested columns.
    """
    raise NotImplementedError("Implement in Stage 1")


if __name__ == "__main__":
    pass
