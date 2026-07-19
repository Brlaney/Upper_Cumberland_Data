#!/usr/bin/env python3
"""
Full ACS5 variable extraction for Putnam County (Detailed + Subject + Profile tables).

Unlike pipeline.py (which pulls a curated subset of ~17 hand-picked variables),
this module pulls the entire variable catalog the Census API exposes for ACS5
Detailed Tables (B/C-prefix), Subject Tables (S-prefix), and Data Profile
Tables (DP-prefix), for every available vintage year, at county and tract
geography. Output is long/tidy (one row per year/geography/variable/value)
rather than wide, since a single ACS5 vintage carries on the order of tens of
thousands of variables.

The `geoid` column uses the same state+county(+tract) zero-padded construction
as `tract_geoid` in pipeline.py's fetch_acs_tract_profile, so this long table
merges directly onto existing processed outputs without new join logic.

Usage:
    python -m apps.analytics.census.full_extract
    python -m apps.analytics.census.full_extract --years all
    python -m apps.analytics.census.full_extract --years 2018-2023
    python -m apps.analytics.census.full_extract --datasets acs5_profile --geography county
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import requests

from .pipeline import (
    CATALOG_URL,
    COUNTY_FIPS,
    COUNTY_NAME,
    STATE_FIPS,
    _build_query_params,
    configure_logging,
    get_session,
    load_api_key,
    parse_base_url,
    parse_dataset_path,
    request_json,
    rows_to_df,
    save_json,
)

DATASET_PATH_PATTERNS: Dict[str, str] = {
    "acs5_detailed": r"(\d{4})/acs/acs5",
    "acs5_subject": r"(\d{4})/acs/acs5/subject",
    "acs5_profile": r"(\d{4})/acs/acs5/profile",
}
DATASET_CHOICES: List[str] = list(DATASET_PATH_PATTERNS.keys())
GEOGRAPHY_CHOICES: List[str] = ["county", "tract", "voting district"]
GEOGRAPHY_META_COLUMNS: Tuple[str, ...] = ("NAME", "state", "county", "tract", "voting district")
NON_DATA_VARIABLE_CODES: Set[str] = {"for", "in", "ucgid", "NAME", "GEO_ID"}
MANIFEST_COLUMNS: List[str] = [
    "dataset",
    "acs_year",
    "geography_level",
    "variable_count",
    "row_count",
    "file_path",
    "fetched_at_utc",
    "resumed_from_existing_file",
]


@dataclass(frozen=True)
class DatasetSource:
    key: str
    year: int
    base_url: str
    geography_link: Optional[str]


def discover_dataset_sources(session: requests.Session, dataset_keys: List[str]) -> List[DatasetSource]:
    catalog = request_json(session, CATALOG_URL, timeout=90)
    compiled = {key: re.compile(DATASET_PATH_PATTERNS[key]) for key in dataset_keys}
    sources: List[DatasetSource] = []
    for ds in catalog.get("dataset", []):
        base_url = parse_base_url(ds)
        if not base_url:
            continue
        path = parse_dataset_path(base_url)
        for key, rx in compiled.items():
            match = rx.fullmatch(path)
            if match:
                sources.append(
                    DatasetSource(
                        key=key,
                        year=int(match.group(1)),
                        base_url=base_url,
                        geography_link=ds.get("c_geographyLink"),
                    )
                )
                break
    return sources


def supported_geographies(session: requests.Session, geography_link: Optional[str]) -> Set[str]:
    if not geography_link:
        return set()
    try:
        payload = request_json(session, geography_link, timeout=40)
    except Exception:
        return set()
    fips_entries = payload.get("fips", []) if isinstance(payload, dict) else []
    return {str(item.get("name", "")).strip().lower() for item in fips_entries}


def fetch_variable_catalog(session: requests.Session, base_url: str) -> Dict[str, Dict[str, str]]:
    payload = request_json(session, f"{base_url}/variables.json", timeout=60)
    variables = payload.get("variables", {}) if isinstance(payload, dict) else {}
    catalog: Dict[str, Dict[str, str]] = {}
    for code, meta in variables.items():
        if code in NON_DATA_VARIABLE_CODES or not isinstance(meta, dict):
            continue
        if meta.get("predicateOnly"):
            continue
        catalog[code] = {"label": str(meta.get("label", "")), "concept": str(meta.get("concept", ""))}
    return catalog


def chunk_variable_codes(codes: List[str], batch_size: int) -> List[List[str]]:
    return [codes[i : i + batch_size] for i in range(0, len(codes), batch_size)]


def geography_params(geography_level: str) -> Dict[str, Any]:
    if geography_level == "county":
        return {"for": f"county:{COUNTY_FIPS}", "in": f"state:{STATE_FIPS}"}
    if geography_level == "tract":
        return {"for": "tract:*", "in": [f"state:{STATE_FIPS}", f"county:{COUNTY_FIPS}"]}
    if geography_level == "voting district":
        return {"for": "voting district:*", "in": [f"state:{STATE_FIPS}", f"county:{COUNTY_FIPS}"]}
    raise ValueError(f"Unsupported geography level: {geography_level}")


def build_geoid(row: Dict[str, Any], geography_level: str) -> str:
    state = str(row.get("state", "")).strip().zfill(2)
    county = str(row.get("county", "")).strip().zfill(3)
    if geography_level == "county":
        return f"{state}{county}"
    if geography_level == "tract":
        tract = str(row.get("tract", "")).strip().zfill(6)
        return f"{state}{county}{tract}"
    if geography_level == "voting district":
        vtd = str(row.get("voting district", "")).strip()
        return f"{state}{county}{vtd}"
    raise ValueError(f"Unsupported geography level: {geography_level}")


def request_json_with_retry(
    session: requests.Session,
    url: str,
    params: List[Tuple[str, Any]],
    *,
    timeout: int = 60,
    max_attempts: int = 3,
    sleep_seconds: float = 0.3,
) -> Optional[Any]:
    logger = logging.getLogger(__name__)
    for attempt in range(1, max_attempts + 1):
        try:
            result = request_json(session, url, params=params, timeout=timeout)
            time.sleep(sleep_seconds)
            return result
        except Exception as exc:
            logger.debug("Attempt %d/%d failed for %s: %s", attempt, max_attempts, url, exc)
            if attempt < max_attempts:
                time.sleep(sleep_seconds * (2**attempt))
    logger.warning("Giving up after %d attempts: %s", max_attempts, url)
    return None


def batch_payload_to_long_df(
    payload: Any,
    *,
    dataset_key: str,
    acs_year: int,
    geography_level: str,
    variable_catalog: Dict[str, Dict[str, str]],
) -> pd.DataFrame:
    columns = [
        "dataset",
        "acs_year",
        "geography_level",
        "geoid",
        "geography_name",
        "variable_code",
        "variable_label",
        "value",
    ]
    df = rows_to_df(payload)
    if df.empty:
        return pd.DataFrame(columns=columns)

    meta_cols = [c for c in GEOGRAPHY_META_COLUMNS if c in df.columns]
    value_cols = [c for c in df.columns if c not in meta_cols]
    if not value_cols:
        return pd.DataFrame(columns=columns)

    work = df.copy()
    work["geoid"] = work.apply(lambda r: build_geoid(r.to_dict(), geography_level), axis=1)
    id_vars = ["geoid"] + (["NAME"] if "NAME" in work.columns else [])
    long_df = work.melt(id_vars=id_vars, value_vars=value_cols, var_name="variable_code", value_name="value")
    if "NAME" in long_df.columns:
        long_df.rename(columns={"NAME": "geography_name"}, inplace=True)
    else:
        long_df["geography_name"] = ""
    long_df["dataset"] = dataset_key
    long_df["acs_year"] = acs_year
    long_df["geography_level"] = geography_level
    long_df["variable_label"] = long_df["variable_code"].map(lambda c: variable_catalog.get(c, {}).get("label", ""))
    return long_df[columns]


def parse_years_arg(values: Optional[List[str]], available_years: List[int]) -> List[int]:
    if not available_years:
        return []
    if not values:
        return [max(available_years)]
    if any(v.strip().lower() == "all" for v in values):
        return sorted(available_years, reverse=True)

    selected: Set[int] = set()
    for token in values:
        token = token.strip()
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start, end = int(start_str), int(end_str)
            selected.update(y for y in available_years if start <= y <= end)
        else:
            year = int(token)
            if year in available_years:
                selected.add(year)
    return sorted(selected, reverse=True)


def output_csv_path(output_dir: Path, dataset_key: str, year: int, geography_level: str) -> Path:
    geo_slug = geography_level.replace(" ", "_")
    return output_dir / dataset_key / f"{year}_{geo_slug}.csv"


def _manifest_row(
    dataset_key: str, year: int, geography_level: str, path: Path, df: pd.DataFrame, *, resumed: bool
) -> Dict[str, Any]:
    return {
        "dataset": dataset_key,
        "acs_year": year,
        "geography_level": geography_level,
        "variable_count": int(df["variable_code"].nunique()) if "variable_code" in df.columns and not df.empty else 0,
        "row_count": int(len(df)),
        "file_path": str(path),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed_from_existing_file": resumed,
    }


def run_full_extract(args: argparse.Namespace) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()
    session = get_session()

    dataset_keys: List[str] = args.datasets
    requested_geography_levels: List[str] = args.geography

    sources = discover_dataset_sources(session, dataset_keys)
    sources_by_key: Dict[str, List[DatasetSource]] = {}
    for source in sources:
        sources_by_key.setdefault(source.key, []).append(source)

    manifest_rows: List[Dict[str, Any]] = []
    geography_findings: Dict[str, Dict[str, List[str]]] = {}
    skipped_batches: List[Dict[str, Any]] = []

    for dataset_key in dataset_keys:
        dataset_sources = sorted(sources_by_key.get(dataset_key, []), key=lambda s: s.year, reverse=True)
        if not dataset_sources:
            logger.warning("No catalog entries found for dataset %s", dataset_key)
            continue

        available_years = [s.year for s in dataset_sources]
        selected_years = parse_years_arg(args.years, available_years)
        sources_by_year = {s.year: s for s in dataset_sources}

        for year in selected_years:
            source = sources_by_year.get(year)
            if source is None:
                logger.warning("Requested year %s not available for %s", year, dataset_key)
                continue

            supported = supported_geographies(session, source.geography_link)
            geography_findings.setdefault(dataset_key, {})[str(year)] = sorted(supported)

            geo_levels_to_fetch = [g for g in requested_geography_levels if g in supported]
            missing = [g for g in requested_geography_levels if g not in supported]
            if missing:
                logger.info("%s %s does not support geography level(s): %s", dataset_key, year, missing)
            if not geo_levels_to_fetch:
                continue

            pending_paths = {g: output_csv_path(output_dir, dataset_key, year, g) for g in geo_levels_to_fetch}
            already_done = {
                g: p for g, p in pending_paths.items() if p.exists() and p.stat().st_size > 0 and not args.force
            }
            to_fetch = {g: p for g, p in pending_paths.items() if g not in already_done}

            for geography_level, path in already_done.items():
                existing_df = pd.read_csv(path)
                manifest_rows.append(_manifest_row(dataset_key, year, geography_level, path, existing_df, resumed=True))
                logger.info("Skipping %s %s %s (already exists)", dataset_key, year, geography_level)

            if not to_fetch:
                continue

            variable_catalog = fetch_variable_catalog(session, source.base_url)
            data_codes = list(variable_catalog.keys())
            batches = chunk_variable_codes(data_codes, args.batch_size)
            logger.info(
                "%s %s: %d variables across %d batches, geography=%s",
                dataset_key,
                year,
                len(data_codes),
                len(batches),
                list(to_fetch.keys()),
            )

            for geography_level, path in to_fetch.items():
                parts: List[pd.DataFrame] = []
                for batch in batches:
                    get_fields = ["NAME", *batch]
                    params = _build_query_params(get_fields, api_key, geography_params(geography_level))
                    payload = request_json_with_retry(
                        session,
                        source.base_url,
                        params,
                        max_attempts=args.max_attempts,
                        sleep_seconds=args.sleep_seconds,
                    )
                    if payload is None:
                        skipped_batches.append(
                            {
                                "dataset": dataset_key,
                                "year": year,
                                "geography_level": geography_level,
                                "batch_first_variable": batch[0],
                                "batch_size": len(batch),
                            }
                        )
                        continue
                    long_df = batch_payload_to_long_df(
                        payload,
                        dataset_key=dataset_key,
                        acs_year=year,
                        geography_level=geography_level,
                        variable_catalog=variable_catalog,
                    )
                    if not long_df.empty:
                        parts.append(long_df)

                combined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                if combined.empty:
                    logger.warning(
                        "No data fetched for %s %s %s; leaving unwritten for retry", dataset_key, year, geography_level
                    )
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                combined.to_csv(path, index=False)
                manifest_rows.append(_manifest_row(dataset_key, year, geography_level, path, combined, resumed=False))

    manifest_df = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    if not manifest_df.empty:
        manifest_df.sort_values(["acs_year", "dataset", "geography_level"], ascending=[False, True, True], inplace=True)
        manifest_df.reset_index(drop=True, inplace=True)
    manifest_csv = output_dir / "manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    manifest_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "county_name": COUNTY_NAME,
        "state_fips": STATE_FIPS,
        "county_fips": COUNTY_FIPS,
        "datasets": dataset_keys,
        "geography_levels_requested": requested_geography_levels,
        "geography_support_findings": geography_findings,
        "skipped_batches": skipped_batches,
        "files": manifest_df.to_dict(orient="records"),
    }
    save_json(manifest_payload, output_dir / "manifest.json")
    logger.info("Full extract complete. Manifest: %s", manifest_csv)
    return manifest_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full ACS5 (Detailed + Subject + Profile) variable extraction for Putnam County."
    )
    parser.add_argument("--output-dir", default="data-output/analytics/census/full", help="Base output directory")
    parser.add_argument(
        "--years",
        nargs="+",
        default=None,
        help="Years to fetch per dataset. Accepts 'all', single years, and ranges (e.g. 2018-2023). "
        "Default: latest available year only.",
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASET_CHOICES, default=list(DATASET_CHOICES))
    parser.add_argument("--geography", nargs="+", choices=GEOGRAPHY_CHOICES, default=["county", "tract"])
    parser.add_argument("--batch-size", type=int, default=48, help="Variable codes per API request")
    parser.add_argument("--sleep-seconds", type=float, default=0.3, help="Delay between API requests")
    parser.add_argument("--max-attempts", type=int, default=3, help="Retry attempts per batch request")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if output files already exist")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    run_full_extract(args)


if __name__ == "__main__":
    main()
