from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_PARQUET_AVAILABLE: bool | None = None


def is_parquet_available() -> bool:
    """Detect whether a Parquet engine can actually be imported in this OS/policy environment."""
    global _PARQUET_AVAILABLE
    if _PARQUET_AVAILABLE is not None:
        return _PARQUET_AVAILABLE
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            _PARQUET_AVAILABLE = True
            return True
        except Exception as exc:
            logger.debug("Parquet engine %s unavailable: %s", mod, exc)
    _PARQUET_AVAILABLE = False
    logger.info("Parquet native DLL blocked/unavailable; falling back to local .pkl.gz cache.")
    return False


def resolve_cache_path(base_parquet_path: Path) -> Path:
    """Return `.parquet` path if Parquet engine works, else `.pkl.gz` sibling path."""
    if is_parquet_available():
        return base_parquet_path
    return base_parquet_path.with_suffix(".pkl.gz")


def cache_exists(base_parquet_path: Path) -> bool:
    return base_parquet_path.exists() or base_parquet_path.with_suffix(".pkl.gz").exists()


def save_dataframe(df: pd.DataFrame, base_parquet_path: Path, index: bool = False) -> Path:
    base_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    target = resolve_cache_path(base_parquet_path)
    if target.suffix == ".parquet":
        df.to_parquet(target, index=index)
    else:
        to_save = df if index else df.reset_index(drop=True)
        to_save.to_pickle(target, compression="gzip")
    return target


def load_dataframe(base_parquet_path: Path) -> pd.DataFrame:
    if is_parquet_available() and base_parquet_path.exists():
        return pd.read_parquet(base_parquet_path)
    pkl_path = base_parquet_path.with_suffix(".pkl.gz")
    if pkl_path.exists():
        return pd.read_pickle(pkl_path, compression="gzip")
    if base_parquet_path.exists():
        return pd.read_parquet(base_parquet_path)
    raise FileNotFoundError(f"Cache file not found: {base_parquet_path} (or {pkl_path})")
