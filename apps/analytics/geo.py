"""
Shared geospatial helpers: lazy geopandas import and cached downloads.
"""

from __future__ import annotations

import logging
from pathlib import Path

import requests

LOGGER = logging.getLogger(__name__)


def require_geopandas():
    """Import geopandas lazily with a clear message."""
    try:
        import geopandas as gpd  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "geopandas is required for geometry workflows. Install geopandas in your environment."
        ) from exc
    return gpd


def download_cached(url: str, cache_path: Path, allow_downloads: bool = True, timeout: int = 120) -> Path:
    """Download a file once and reuse from cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return cache_path
    if not allow_downloads:
        raise FileNotFoundError(
            f"Cache file missing and downloads disabled: {cache_path}. "
            f"Enable downloads or pre-populate the cache."
        )
    LOGGER.info("Downloading %s -> %s", url, cache_path)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    cache_path.write_bytes(response.content)
    return cache_path
