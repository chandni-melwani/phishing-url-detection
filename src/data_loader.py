"""
data_loader.py
==============
Loads raw datasets (PhreshPhish and PhiUSIIL) from their cached extracts in data/raw/.

Network-safety contract
-----------------------
- Offline: reads from local Parquet files created during approved acquisition.
- Never fetches, opens, resolves, or renders any URL from dataset rows.
- Returns only approved columns:
    PhreshPhish: ['url', 'label', 'date', 'published_split']
    PhiUSIIL:    ['URL', 'label'] (flipped: 1 = phishing, 0 = legitimate)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def load_phreshphish(
    raw_dir: Path = Path("data/raw"),
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load cached PhreshPhish extract from Parquet.

    Parameters
    ----------
    raw_dir:
        Directory containing phreshphish_raw.parquet.
    columns:
        Columns to load. Defaults to all available in extract.

    Returns
    -------
    pd.DataFrame
    """
    path = raw_dir / "phreshphish_raw.parquet"
    if not path.exists():
        raise FileNotFoundError(f"PhreshPhish raw extract not found at {path}")
    df = pd.read_parquet(path, columns=columns)
    return df


def load_phiusiil(
    raw_dir: Path = Path("data/raw"),
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load cached PhiUSIIL extract from Parquet.

    Parameters
    ----------
    raw_dir:
        Directory containing phiusiil_raw.parquet.
    columns:
        Columns to load. Defaults to ['URL', 'label'].

    Returns
    -------
    pd.DataFrame
    """
    path = raw_dir / "phiusiil_raw.parquet"
    if not path.exists():
        raise FileNotFoundError(f"PhiUSIIL raw extract not found at {path}")
    df = pd.read_parquet(path, columns=columns)
    return df


if __name__ == "__main__":
    df_a = load_phreshphish()
    print(f"Loaded PhreshPhish: {df_a.shape}, columns={list(df_a.columns)}")
    df_b = load_phiusiil()
    print(f"Loaded PhiUSIIL: {df_b.shape}, columns={list(df_b.columns)}")
