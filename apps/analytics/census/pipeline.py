#!/usr/bin/env python3
"""
Unified Putnam County (TN) Census data pipeline.

What this script does:
1. Discovers county-capable Census API datasets (optional, metadata inventory).
2. Pulls core Putnam County datasets (ACS, Decennial PL, CBP, PEP).
3. Pulls tract and voting-district breakdowns where available.
4. Saves cleaned CSV/JSON outputs to a consistent folder layout.

Usage:
    python -m apps.analytics.census.pipeline
    python -m apps.analytics.census.pipeline --probe-putnam --max-discovery-datasets 300
    python -m apps.analytics.census.pipeline --skip-discovery
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import certifi
import pandas as pd
import requests
from dotenv import load_dotenv

STATE_FIPS = "47"
COUNTY_FIPS = "141"
COUNTY_NAME = "Putnam County, Tennessee"
COUNTY_GEOID = f"{STATE_FIPS}{COUNTY_FIPS}"

CATALOG_URL = "https://api.census.gov/data.json"


@dataclass
class PipelinePaths:
    base_dir: Path
    raw_dir: Path
    processed_dir: Path
    metadata_dir: Path


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_api_key() -> str:
    load_dotenv()
    load_dotenv(".env.local", override=True)
    key = os.getenv("CENSUS_API_KEY", "").strip() or os.getenv("CENSUS_API_KEY_OLD", "").strip()
    if not key:
        logging.getLogger(__name__).warning(
            "CENSUS_API_KEY not found. Requests may still work for low-volume usage."
        )
    return key


def build_paths(base_dir: str) -> PipelinePaths:
    root = Path(base_dir)
    raw = root / "raw"
    processed = root / "processed"
    metadata = root / "metadata"
    for p in (root, raw, processed, metadata):
        p.mkdir(parents=True, exist_ok=True)
    return PipelinePaths(base_dir=root, raw_dir=raw, processed_dir=processed, metadata_dir=metadata)


def get_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "putnam-census-pipeline/1.0",
            "Accept": "application/json",
        }
    )
    return session


def request_json(
    session: requests.Session, url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 60
) -> Any:
    response = session.get(url, params=params, timeout=timeout, verify=certifi.where())
    response.raise_for_status()
    return response.json()


def dedupe_columns(columns: Iterable[str]) -> List[str]:
    seen: Dict[str, int] = {}
    result: List[str] = []
    for col in columns:
        if col not in seen:
            seen[col] = 0
            result.append(col)
            continue
        seen[col] += 1
        result.append(f"{col}_{seen[col]}")
    return result


def rows_to_df(rows: List[List[Any]]) -> pd.DataFrame:
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame()
    if len(rows) == 1:
        return pd.DataFrame(columns=rows[0])
    header = dedupe_columns([str(c) for c in rows[0]])
    return pd.DataFrame(rows[1:], columns=header)


def coerce_numeric(df: pd.DataFrame, exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
    excluded = set(exclude or [])
    out = df.copy()
    for col in out.columns:
        if col in excluded:
            continue
        converted = pd.to_numeric(out[col], errors="coerce")
        # Keep numeric conversion when there is meaningful numeric content.
        if converted.notna().sum() >= max(1, int(0.75 * len(out))):
            out[col] = converted
    return out


def save_table(df: pd.DataFrame, csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_base_url(dataset: Dict[str, Any]) -> Optional[str]:
    for dist in dataset.get("distribution", []):
        access_url = dist.get("accessURL")
        if isinstance(access_url, str) and access_url.startswith("http"):
            return access_url
    return None


def parse_dataset_path(base_url: str) -> str:
    marker = "/data/"
    if marker not in base_url:
        return base_url
    return base_url.split(marker, 1)[1].strip("/")


def discover_latest_year_for_pattern(session: requests.Session, pattern: str) -> Optional[int]:
    """
    Return the latest dataset year matching a dataset path regex that captures year in group 1.
    Example pattern: r"(\\d{4})/acs/acs5"
    """
    catalog = request_json(session, CATALOG_URL, timeout=90)
    rx = re.compile(pattern)
    years: List[int] = []
    for ds in catalog.get("dataset", []):
        base_url = parse_base_url(ds)
        if not base_url:
            continue
        path = parse_dataset_path(base_url)
        m = rx.fullmatch(path)
        if m:
            years.append(int(m.group(1)))
    return max(years) if years else None


def choose_probe_variable(variables_payload: Dict[str, Any]) -> Optional[str]:
    variables = variables_payload.get("variables", {})
    blocked = {"for", "in", "ucgid", "NAME"}
    for key, meta in variables.items():
        if key in blocked:
            continue
        if meta.get("predicateOnly"):
            continue
        predicate_type = str(meta.get("predicateType", "")).lower()
        if predicate_type in {"int", "float", "string"}:
            return key
    return None


def probe_putnam_query(
    session: requests.Session, base_url: str, api_key: str
) -> Tuple[str, Optional[int], str]:
    """
    Returns (status, row_count, message):
      - status: ok | warning | error
    """
    params: Dict[str, Any] = {
        "get": "NAME",
        "for": f"county:{COUNTY_FIPS}",
        "in": f"state:{STATE_FIPS}",
    }
    if api_key:
        params["key"] = api_key

    try:
        payload = request_json(session, base_url, params=params, timeout=40)
        row_count = max(0, len(payload) - 1) if isinstance(payload, list) else None
        return "ok", row_count, "NAME probe succeeded"
    except Exception as name_exc:
        # Fallback for endpoints where NAME is unavailable.
        variables_url = f"{base_url}/variables.json"
        try:
            variables_payload = request_json(session, variables_url, timeout=40)
            fallback_var = choose_probe_variable(variables_payload)
            if not fallback_var:
                return "warning", None, f"NAME probe failed; no fallback variable ({name_exc})"

            fallback_params = dict(params)
            fallback_params["get"] = fallback_var
            payload = request_json(session, base_url, params=fallback_params, timeout=40)
            row_count = max(0, len(payload) - 1) if isinstance(payload, list) else None
            return "ok", row_count, f"Fallback probe succeeded with {fallback_var}"
        except Exception as fallback_exc:
            return "error", None, f"Probe failed ({name_exc}); fallback failed ({fallback_exc})"


def discover_county_datasets(
    session: requests.Session,
    api_key: str,
    max_datasets: Optional[int] = None,
    probe_putnam: bool = False,
) -> pd.DataFrame:
    logger = logging.getLogger(__name__)
    catalog = request_json(session, CATALOG_URL, timeout=90)
    datasets = catalog.get("dataset", [])
    if max_datasets is not None:
        datasets = datasets[:max_datasets]

    records: List[Dict[str, Any]] = []
    total = len(datasets)
    logger.info("Discovering county-capable datasets across %d catalog entries", total)

    for idx, dataset in enumerate(datasets, start=1):
        base_url = parse_base_url(dataset)
        if not base_url:
            continue

        dataset_path = parse_dataset_path(base_url)
        title = dataset.get("title", "")
        vintage = dataset.get("c_vintage")
        geography_link = dataset.get("c_geographyLink")

        county_supported = False
        geography_error = ""
        if geography_link:
            try:
                geography_payload = request_json(session, geography_link, timeout=40)
                fips_entries = geography_payload.get("fips", []) if isinstance(geography_payload, dict) else []
                county_supported = any(
                    "county" in str(item.get("name", "")).lower() for item in fips_entries
                )
            except Exception as exc:
                geography_error = str(exc)

        probe_status = ""
        probe_rows: Optional[int] = None
        probe_message = ""
        if county_supported and probe_putnam:
            probe_status, probe_rows, probe_message = probe_putnam_query(session, base_url, api_key)

        records.append(
            {
                "dataset_path": dataset_path,
                "title": title,
                "vintage": vintage,
                "base_url": base_url,
                "county_supported": county_supported,
                "probe_status": probe_status,
                "probe_rows": probe_rows,
                "probe_message": probe_message,
                "geography_error": geography_error,
            }
        )

        if idx % 100 == 0:
            logger.info("Discovery progress: %d/%d", idx, total)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df.sort_values(["county_supported", "dataset_path"], ascending=[False, True], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _build_query_params(
    get_fields: List[str], api_key: str, geography: Dict[str, Any]
) -> List[Tuple[str, Any]]:
    params: List[Tuple[str, Any]] = [("get", ",".join(get_fields))]
    for key, value in geography.items():
        if isinstance(value, (list, tuple)):
            for item in value:
                params.append((key, item))
        else:
            params.append((key, value))
    if api_key:
        params.append(("key", api_key))
    return params


def census_query(
    session: requests.Session, base_url: str, get_fields: List[str], api_key: str, geography: Dict[str, Any]
) -> pd.DataFrame:
    payload = request_json(session, base_url, params=_build_query_params(get_fields, api_key, geography))
    return rows_to_df(payload)


def fetch_acs_county_summary(session: requests.Session, api_key: str, acs_year: int) -> pd.DataFrame:
    vars_map = {
        "B01003_001E": "total_population",
        "B01002_001E": "median_age",
        "B19013_001E": "median_household_income",
        "B17001_002E": "poverty_count",
        "B25077_001E": "median_home_value",
        "B25064_001E": "median_gross_rent",
        "B23025_003E": "labor_force",
        "B23025_005E": "unemployed",
        "B15003_001E": "education_base_population_25_plus",
        "B15003_022E": "bachelors_count",
        "B15003_023E": "masters_count",
        "B15003_024E": "professional_degree_count",
        "B15003_025E": "doctorate_count",
        "B02001_002E": "white_count",
        "B02001_003E": "black_count",
        "B02001_005E": "asian_count",
        "B03003_003E": "hispanic_count",
    }
    base_url = f"https://api.census.gov/data/{acs_year}/acs/acs5"
    df = census_query(
        session,
        base_url,
        get_fields=["NAME", *vars_map.keys()],
        api_key=api_key,
        geography={"for": f"county:{COUNTY_FIPS}", "in": f"state:{STATE_FIPS}"},
    )
    df.rename(columns=vars_map, inplace=True)
    df = coerce_numeric(df, exclude={"NAME", "state", "county"})
    df["acs_year"] = acs_year

    # Derived indicators.
    degree_cols = [
        "bachelors_count",
        "masters_count",
        "professional_degree_count",
        "doctorate_count",
    ]
    for col in degree_cols:
        if col not in df.columns:
            df[col] = pd.NA
    df["bachelors_plus_count"] = df[degree_cols].sum(axis=1, min_count=1)

    if {"labor_force", "unemployed"}.issubset(df.columns):
        df["unemployment_rate_pct"] = (df["unemployed"] / df["labor_force"]) * 100.0
    if {"poverty_count", "total_population"}.issubset(df.columns):
        df["poverty_rate_pct"] = (df["poverty_count"] / df["total_population"]) * 100.0
    if {"bachelors_plus_count", "education_base_population_25_plus"}.issubset(df.columns):
        df["bachelors_plus_rate_pct"] = (
            df["bachelors_plus_count"] / df["education_base_population_25_plus"]
        ) * 100.0

    return df


def fetch_acs_tract_profile(session: requests.Session, api_key: str, acs_year: int) -> pd.DataFrame:
    vars_map = {
        "B01003_001E": "total_population",
        "B19013_001E": "median_household_income",
        "B17001_002E": "poverty_count",
        "B25077_001E": "median_home_value",
        "B25064_001E": "median_gross_rent",
        "B23025_003E": "labor_force",
        "B23025_005E": "unemployed",
        "B02001_002E": "white_count",
        "B02001_003E": "black_count",
        "B02001_005E": "asian_count",
        "B03003_003E": "hispanic_count",
    }
    base_url = f"https://api.census.gov/data/{acs_year}/acs/acs5"
    df = census_query(
        session,
        base_url,
        get_fields=["NAME", *vars_map.keys()],
        api_key=api_key,
        geography={"for": "tract:*", "in": [f"state:{STATE_FIPS}", f"county:{COUNTY_FIPS}"]},
    )

    df.rename(columns=vars_map, inplace=True)
    df = coerce_numeric(df, exclude={"NAME", "state", "county", "tract"})
    if {"state", "county", "tract"}.issubset(df.columns):
        df["tract_geoid"] = (
            df["state"].astype(str).str.zfill(2)
            + df["county"].astype(str).str.zfill(3)
            + df["tract"].astype(str).str.zfill(6)
        )
    df["acs_year"] = acs_year

    if {"labor_force", "unemployed"}.issubset(df.columns):
        df["unemployment_rate_pct"] = (df["unemployed"] / df["labor_force"]) * 100.0
    if {"poverty_count", "total_population"}.issubset(df.columns):
        df["poverty_rate_pct"] = (df["poverty_count"] / df["total_population"]) * 100.0

    return df


def fetch_acs_county_timeseries(
    session: requests.Session, api_key: str, start_year: int, end_year: int
) -> pd.DataFrame:
    logger = logging.getLogger(__name__)
    vars_map = {
        "B01003_001E": "total_population",
        "B19013_001E": "median_household_income",
        "B17001_002E": "poverty_count",
        "B25077_001E": "median_home_value",
        "B23025_003E": "labor_force",
        "B23025_005E": "unemployed",
    }
    rows: List[pd.DataFrame] = []
    for year in range(start_year, end_year + 1):
        url = f"https://api.census.gov/data/{year}/acs/acs5"
        try:
            df = census_query(
                session,
                url,
                get_fields=["NAME", *vars_map.keys()],
                api_key=api_key,
                geography={"for": f"county:{COUNTY_FIPS}", "in": f"state:{STATE_FIPS}"},
            )
            df.rename(columns=vars_map, inplace=True)
            df["acs_year"] = year
            rows.append(df)
        except Exception as exc:
            logger.debug("Skipping ACS %s due to error: %s", year, exc)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out = coerce_numeric(out, exclude={"NAME", "state", "county"})
    if {"labor_force", "unemployed"}.issubset(out.columns):
        out["unemployment_rate_pct"] = (out["unemployed"] / out["labor_force"]) * 100.0
    if {"poverty_count", "total_population"}.issubset(out.columns):
        out["poverty_rate_pct"] = (out["poverty_count"] / out["total_population"]) * 100.0
    return out.sort_values("acs_year").reset_index(drop=True)


def fetch_decennial_pl_county(session: requests.Session, api_key: str) -> pd.DataFrame:
    vars_map = {
        "P1_001N": "total_population_2020",
        "P1_003N": "white_alone_2020",
        "P1_004N": "black_alone_2020",
        "P1_005N": "native_alone_2020",
        "P1_006N": "asian_alone_2020",
        "P1_007N": "pacific_islander_alone_2020",
        "P1_008N": "other_race_alone_2020",
        "P1_009N": "two_or_more_races_2020",
        "P2_002N": "hispanic_or_latino_2020",
        "P2_005N": "non_hispanic_white_alone_2020",
    }
    base_url = "https://api.census.gov/data/2020/dec/pl"
    df = census_query(
        session,
        base_url,
        get_fields=["NAME", *vars_map.keys()],
        api_key=api_key,
        geography={"for": f"county:{COUNTY_FIPS}", "in": f"state:{STATE_FIPS}"},
    )
    df.rename(columns=vars_map, inplace=True)
    return coerce_numeric(df, exclude={"NAME", "state", "county"})


def fetch_decennial_pl_vtd(session: requests.Session, api_key: str) -> pd.DataFrame:
    vars_map = {
        "P1_001N": "total_population_2020",
        "P1_003N": "white_alone_2020",
        "P1_004N": "black_alone_2020",
        "P1_005N": "native_alone_2020",
        "P1_006N": "asian_alone_2020",
        "P1_007N": "pacific_islander_alone_2020",
        "P1_008N": "other_race_alone_2020",
        "P1_009N": "two_or_more_races_2020",
        "P2_002N": "hispanic_or_latino_2020",
    }
    base_url = "https://api.census.gov/data/2020/dec/pl"
    params = _build_query_params(
        get_fields=["NAME", *vars_map.keys()],
        api_key=api_key,
        geography={"for": "voting district:*", "in": [f"state:{STATE_FIPS}", f"county:{COUNTY_FIPS}"]},
    )
    payload = request_json(session, base_url, params=params)
    df = rows_to_df(payload)
    df.rename(columns=vars_map, inplace=True)
    df = coerce_numeric(df, exclude={"NAME", "state", "county", "voting district"})
    if "voting district" in df.columns:
        df.rename(columns={"voting district": "vtd"}, inplace=True)

    if {"state", "county", "vtd"}.issubset(df.columns):
        df["vtd_geoid"] = (
            df["state"].astype(str).str.zfill(2)
            + df["county"].astype(str).str.zfill(3)
            + df["vtd"].astype(str)
        )
    return df


def fetch_cbp_county_naics(session: requests.Session, api_key: str, cbp_year: int) -> pd.DataFrame:
    base_url = f"https://api.census.gov/data/{cbp_year}/cbp"
    params = {
        "get": "NAME,NAICS2017,NAICS2017_LABEL,ESTAB,EMP,PAYANN",
        "for": f"county:{COUNTY_FIPS}",
        "in": f"state:{STATE_FIPS}",
        "LFO": "001",
        "EMPSZES": "001",
        "NAICS2017": "*",
    }
    if api_key:
        params["key"] = api_key

    payload = request_json(session, base_url, params=params)
    df = rows_to_df(payload)
    df = coerce_numeric(df, exclude={"NAME", "state", "county", "NAICS2017", "NAICS2017_LABEL", "LFO", "EMPSZES"})
    df["cbp_year"] = cbp_year
    return df


def discover_pep_population_years(session: requests.Session, county_only: bool = True) -> List[int]:
    catalog = request_json(session, CATALOG_URL, timeout=90)
    years: List[int] = []
    for ds in catalog.get("dataset", []):
        base_url = parse_base_url(ds)
        if not base_url:
            continue
        path = parse_dataset_path(base_url)
        if not re.fullmatch(r"\d{4}/pep/population", path):
            continue
        if county_only:
            geo_link = ds.get("c_geographyLink")
            if not isinstance(geo_link, str) or not geo_link:
                continue
            try:
                geo_payload = request_json(session, geo_link, timeout=40)
                fips_entries = geo_payload.get("fips", []) if isinstance(geo_payload, dict) else []
                county_supported = any(str(item.get("name", "")).lower() == "county" for item in fips_entries)
                if not county_supported:
                    continue
            except Exception:
                continue
        year = int(path.split("/", 1)[0])
        years.append(year)
    return sorted(set(years))


def fetch_pep_population_timeseries(session: requests.Session, api_key: str) -> pd.DataFrame:
    logger = logging.getLogger(__name__)
    years = discover_pep_population_years(session, county_only=True)
    rows: List[pd.DataFrame] = []
    for year in years:
        url = f"https://api.census.gov/data/{year}/pep/population"
        try:
            variables_payload = request_json(session, f"{url}/variables.json", timeout=40)
            variables = variables_payload.get("variables", {})
            if "POP" in variables:
                pop_var = "POP"
            elif f"POP_{year}" in variables:
                pop_var = f"POP_{year}"
            else:
                pop_candidates = [k for k in variables.keys() if re.fullmatch(r"POP_\d{4}", str(k))]
                pop_var = sorted(pop_candidates)[-1] if pop_candidates else "POP"
            name_var = "NAME" if "NAME" in variables else ("GEONAME" if "GEONAME" in variables else "NAME")
        except Exception:
            name_var, pop_var = "NAME", "POP"

        params = {
            "get": f"{name_var},{pop_var}",
            "for": f"county:{COUNTY_FIPS}",
            "in": f"state:{STATE_FIPS}",
        }
        if api_key:
            params["key"] = api_key
        try:
            payload = request_json(session, url, params=params)
            df = rows_to_df(payload)
            if name_var in df.columns and name_var != "NAME":
                df.rename(columns={name_var: "NAME"}, inplace=True)
            if pop_var in df.columns and pop_var != "POP":
                df.rename(columns={pop_var: "POP"}, inplace=True)
            df["pep_year"] = year
            rows.append(df)
        except Exception as exc:
            logger.debug("Skipping PEP %s due to error: %s", year, exc)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out = coerce_numeric(out, exclude={"NAME", "state", "county"})
    return out.sort_values("pep_year").reset_index(drop=True)


def fetch_gazetteer_land_water(session: requests.Session) -> Dict[str, Any]:
    gaz_url = (
        "https://www2.census.gov/geo/docs/maps-data/data/"
        "gazetteer/Gaz_counties_national.zip"
    )
    response = session.get(gaz_url, timeout=120, verify=certifi.where())
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        txt_name = next(name for name in zf.namelist() if name.lower().endswith(".txt"))
        with zf.open(txt_name) as txt_file:
            gaz = pd.read_csv(
                txt_file,
                sep="\t",
                dtype=str,
                usecols=["GEOID", "ALAND", "AWATER"],
                encoding="latin-1",
            )

    rec = gaz.loc[gaz["GEOID"] == COUNTY_GEOID]
    if rec.empty:
        raise RuntimeError(f"Could not find Gazetteer GEOID={COUNTY_GEOID}")
    land_m2 = int(rec.iloc[0]["ALAND"])
    water_m2 = int(rec.iloc[0]["AWATER"])
    return {
        "geoid": COUNTY_GEOID,
        "land_area_m2": land_m2,
        "water_area_m2": water_m2,
        "land_area_km2": land_m2 / 1_000_000.0,
        "water_area_km2": water_m2 / 1_000_000.0,
    }


def build_putnam_county_profile(
    acs_county_df: pd.DataFrame,
    pl_county_df: pd.DataFrame,
    pep_df: pd.DataFrame,
    land_water: Dict[str, Any],
) -> pd.DataFrame:
    if acs_county_df.empty:
        return pd.DataFrame()

    row = acs_county_df.iloc[0].to_dict()
    row.update({f"gazetteer_{k}": v for k, v in land_water.items()})

    if "total_population" in row and land_water.get("land_area_km2"):
        row["population_density_per_km2"] = row["total_population"] / land_water["land_area_km2"]

    if not pl_county_df.empty:
        pl_row = pl_county_df.iloc[0].to_dict()
        for key, value in pl_row.items():
            if key in {"NAME", "state", "county"}:
                continue
            row[key] = value

    if not pep_df.empty:
        pep_latest = pep_df.sort_values("pep_year").iloc[-1].to_dict()
        row["pep_latest_year"] = pep_latest.get("pep_year")
        row["pep_latest_population"] = pep_latest.get("POP")

    return pd.DataFrame([row])


def build_freshness_report(
    latest_years: Dict[str, Optional[int]],
    selected_years: Dict[str, Optional[int]],
) -> Dict[str, Any]:
    up_to_date_flags = {}
    for key in ("acs5", "cbp"):
        latest = latest_years.get(key)
        selected = selected_years.get(key)
        up_to_date_flags[key] = bool(latest and selected and latest == selected)

    # PEP is a full timeseries pull; "selected" means latest year observed in pulled data.
    pep_latest = latest_years.get("pep_population")
    pep_selected = selected_years.get("pep_population_latest_in_pull")
    up_to_date_flags["pep_population"] = bool(pep_latest and pep_selected and pep_latest == pep_selected)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_url": CATALOG_URL,
        "county": {"name": COUNTY_NAME, "state_fips": STATE_FIPS, "county_fips": COUNTY_FIPS},
        "latest_available_years": latest_years,
        "selected_years_for_this_run": selected_years,
        "up_to_date_flags": up_to_date_flags,
        "all_selected_are_latest": all(up_to_date_flags.values()) if up_to_date_flags else False,
        "api_endpoints_used": {
            "acs5": f"https://api.census.gov/data/{selected_years.get('acs5')}/acs/acs5"
            if selected_years.get("acs5")
            else None,
            "cbp": f"https://api.census.gov/data/{selected_years.get('cbp')}/cbp"
            if selected_years.get("cbp")
            else None,
            "pep_population_years_source": "https://api.census.gov/data/{year}/pep/population",
            "decennial_pl": "https://api.census.gov/data/2020/dec/pl",
        },
        "notes": [
            "Decennial PL is 2020-only by design.",
            "PEP freshness uses the latest county-queryable PEP year from the Census catalog.",
        ],
    }


def _check(status: str, check_id: str, message: str, details: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": check_id, "status": status, "message": message, "details": details}


def build_accuracy_validation_report(
    session: requests.Session,
    api_key: str,
    acs_year: int,
    acs_county_df: pd.DataFrame,
    acs_tract_df: pd.DataFrame,
    pl_county_df: pd.DataFrame,
    pl_vtd_df: pd.DataFrame,
    cbp_df: pd.DataFrame,
    pep_df: pd.DataFrame,
    latest_years: Dict[str, Optional[int]],
    selected_years: Dict[str, Optional[int]],
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    # Structural checks.
    checks.append(
        _check(
            "pass" if len(acs_county_df) == 1 else "fail",
            "acs_county_single_row",
            "ACS county summary should contain exactly one county row.",
            {"row_count": int(len(acs_county_df))},
        )
    )
    checks.append(
        _check(
            "pass" if len(acs_tract_df) > 0 else "fail",
            "acs_tract_nonempty",
            "ACS tract profile should not be empty.",
            {"row_count": int(len(acs_tract_df))},
        )
    )
    if "tract_geoid" in acs_tract_df.columns and len(acs_tract_df) > 0:
        uniq = int(acs_tract_df["tract_geoid"].nunique(dropna=True))
        checks.append(
            _check(
                "pass" if uniq == len(acs_tract_df) else "warn",
                "acs_tract_unique_geoid",
                "Tract GEOIDs should be unique in tract profile output.",
                {"unique_tract_geoids": uniq, "row_count": int(len(acs_tract_df))},
            )
        )

    checks.append(
        _check(
            "pass" if len(pl_vtd_df) > 0 else "fail",
            "pl_vtd_nonempty",
            "Decennial VTD output should not be empty.",
            {"row_count": int(len(pl_vtd_df))},
        )
    )
    if "vtd_geoid" in pl_vtd_df.columns and len(pl_vtd_df) > 0:
        vuniq = int(pl_vtd_df["vtd_geoid"].nunique(dropna=True))
        checks.append(
            _check(
                "pass" if vuniq == len(pl_vtd_df) else "warn",
                "pl_vtd_unique_geoid",
                "VTD GEOIDs should be unique in VTD output.",
                {"unique_vtd_geoids": vuniq, "row_count": int(len(pl_vtd_df))},
            )
        )

    checks.append(
        _check(
            "pass" if len(cbp_df) > 0 else "fail",
            "cbp_nonempty",
            "CBP output should not be empty.",
            {"row_count": int(len(cbp_df))},
        )
    )
    checks.append(
        _check(
            "pass" if len(pep_df) > 0 else "warn",
            "pep_nonempty",
            "PEP timeseries should not be empty.",
            {"row_count": int(len(pep_df))},
        )
    )

    # Re-query ACS key fields as direct reproducibility proof.
    try:
        payload = request_json(
            session,
            f"https://api.census.gov/data/{acs_year}/acs/acs5",
            params=_build_query_params(
                ["NAME", "B01003_001E", "B19013_001E"],
                api_key,
                {"for": f"county:{COUNTY_FIPS}", "in": f"state:{STATE_FIPS}"},
            ),
            timeout=60,
        )
        verify_df = rows_to_df(payload)
        verify_df = coerce_numeric(verify_df, exclude={"NAME", "state", "county"})
        if not verify_df.empty and not acs_county_df.empty:
            saved_pop = float(acs_county_df.iloc[0].get("total_population"))
            saved_income = float(acs_county_df.iloc[0].get("median_household_income"))
            live_pop = float(verify_df.iloc[0].get("B01003_001E"))
            live_income = float(verify_df.iloc[0].get("B19013_001E"))
            pop_match = saved_pop == live_pop
            inc_match = saved_income == live_income
            checks.append(
                _check(
                    "pass" if pop_match and inc_match else "fail",
                    "acs_requery_match",
                    "Re-queried ACS key values should match saved outputs.",
                    {
                        "saved_total_population": saved_pop,
                        "live_total_population": live_pop,
                        "saved_median_household_income": saved_income,
                        "live_median_household_income": live_income,
                    },
                )
            )
    except Exception as exc:
        checks.append(
            _check(
                "warn",
                "acs_requery_match",
                "Unable to complete ACS re-query validation.",
                {"error": str(exc)},
            )
        )

    # Cross-source consistency checks.
    try:
        if not pl_county_df.empty and not pl_vtd_df.empty:
            county_total = float(pl_county_df.iloc[0].get("total_population_2020"))
            vtd_sum = float(pd.to_numeric(pl_vtd_df["total_population_2020"], errors="coerce").sum())
            diff = vtd_sum - county_total
            status = "pass" if abs(diff) <= max(5, 0.001 * county_total) else "warn"
            checks.append(
                _check(
                    status,
                    "pl_vtd_sum_vs_county_total",
                    "Sum of VTD population should closely match county total population (PL 2020).",
                    {"vtd_sum": vtd_sum, "county_total": county_total, "difference": diff},
                )
            )
    except Exception as exc:
        checks.append(_check("warn", "pl_vtd_sum_vs_county_total", "Could not evaluate PL VTD sum check.", {"error": str(exc)}))

    try:
        if not acs_county_df.empty and not pep_df.empty:
            acs_pop = float(acs_county_df.iloc[0].get("total_population"))
            pep_latest = pep_df.sort_values("pep_year").iloc[-1]
            pep_pop = float(pep_latest.get("POP"))
            gap_pct = abs(acs_pop - pep_pop) / pep_pop * 100.0 if pep_pop else None
            checks.append(
                _check(
                    "pass" if gap_pct is not None and gap_pct <= 5.0 else "warn",
                    "acs_vs_pep_population_gap",
                    "ACS and latest PEP population should be within a reasonable range for the county.",
                    {
                        "acs_population": acs_pop,
                        "pep_population_latest": pep_pop,
                        "pep_latest_year": int(pep_latest.get("pep_year")),
                        "absolute_gap_pct": gap_pct,
                    },
                )
            )
    except Exception as exc:
        checks.append(_check("warn", "acs_vs_pep_population_gap", "Could not evaluate ACS vs PEP population gap.", {"error": str(exc)}))

    # Freshness alignment checks.
    for key, latest_key in (("acs5", "acs5"), ("cbp", "cbp")):
        sel = selected_years.get(key)
        lat = latest_years.get(latest_key)
        checks.append(
            _check(
                "pass" if sel == lat else "warn",
                f"{key}_latest_year_selected",
                f"Selected {key.upper()} year should match latest available catalog year.",
                {"selected_year": sel, "latest_available_year": lat},
            )
        )
    checks.append(
        _check(
            "pass"
            if selected_years.get("pep_population_latest_in_pull") == latest_years.get("pep_population")
            else "warn",
            "pep_latest_year_selected",
            "Latest PEP year in pull should match latest available catalog year.",
            {
                "selected_year": selected_years.get("pep_population_latest_in_pull"),
                "latest_available_year": latest_years.get("pep_population"),
            },
        )
    )

    # Summarize statuses.
    summary = {"pass": 0, "warn": 0, "fail": 0}
    for c in checks:
        summary[c["status"]] = summary.get(c["status"], 0) + 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "county": {"name": COUNTY_NAME, "state_fips": STATE_FIPS, "county_fips": COUNTY_FIPS},
        "selected_years": selected_years,
        "latest_available_years": latest_years,
        "checks": checks,
        "summary": summary,
        "all_checks_passed": summary.get("fail", 0) == 0,
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    paths = build_paths(args.output_dir)
    api_key = load_api_key()
    session = get_session()

    outputs: Dict[str, str] = {}

    # 1) Discovery inventory.
    if not args.skip_discovery:
        discovery_df = discover_county_datasets(
            session=session,
            api_key=api_key,
            max_datasets=args.max_discovery_datasets,
            probe_putnam=args.probe_putnam,
        )
        discovery_csv = paths.metadata_dir / "county_dataset_inventory.csv"
        discovery_json = paths.metadata_dir / "county_dataset_inventory.json"
        save_table(discovery_df, discovery_csv, discovery_json)
        outputs["county_dataset_inventory_csv"] = str(discovery_csv)
        outputs["county_dataset_inventory_json"] = str(discovery_json)
        if not discovery_df.empty:
            logger.info(
                "County-capable datasets discovered: %d",
                int(discovery_df["county_supported"].sum()),
            )

    # 2) Core data pulls.
    if not args.skip_core:
        pep_years_available = discover_pep_population_years(session)
        latest_years = {
            "acs5": discover_latest_year_for_pattern(session, r"(\d{4})/acs/acs5"),
            "cbp": discover_latest_year_for_pattern(session, r"(\d{4})/cbp"),
            "pep_population": (max(pep_years_available) if pep_years_available else None),
            "decennial_pl": 2020,
        }

        selected_acs_year = args.acs_year if args.acs_year is not None else latest_years.get("acs5")
        selected_acs_end_year = args.acs_end_year if args.acs_end_year is not None else latest_years.get("acs5")
        selected_cbp_year = args.cbp_year if args.cbp_year is not None else latest_years.get("cbp")
        selected_acs_start_year = args.acs_start_year

        if selected_acs_year is None:
            raise RuntimeError("Could not determine ACS 5-year vintage. Specify --acs-year explicitly.")
        if selected_acs_end_year is None:
            raise RuntimeError("Could not determine ACS trend end year. Specify --acs-end-year explicitly.")
        if selected_cbp_year is None:
            raise RuntimeError("Could not determine CBP vintage. Specify --cbp-year explicitly.")
        if selected_acs_start_year > selected_acs_end_year:
            raise ValueError(
                f"ACS start year ({selected_acs_start_year}) cannot exceed end year ({selected_acs_end_year})."
            )

        logger.info(
            "Selected vintages: ACS cross-sectional=%s, ACS trend=%s-%s, CBP=%s",
            selected_acs_year,
            selected_acs_start_year,
            selected_acs_end_year,
            selected_cbp_year,
        )
        logger.info(
            "Latest catalog vintages: ACS=%s, CBP=%s, PEP=%s",
            latest_years.get("acs5"),
            latest_years.get("cbp"),
            latest_years.get("pep_population"),
        )

        acs_county_df = fetch_acs_county_summary(session, api_key, selected_acs_year)
        acs_county_csv = paths.processed_dir / "acs_county_summary.csv"
        acs_county_json = paths.processed_dir / "acs_county_summary.json"
        save_table(acs_county_df, acs_county_csv, acs_county_json)
        outputs["acs_county_summary_csv"] = str(acs_county_csv)

        acs_tract_df = fetch_acs_tract_profile(session, api_key, selected_acs_year)
        acs_tract_csv = paths.processed_dir / "acs_tract_profile.csv"
        acs_tract_json = paths.processed_dir / "acs_tract_profile.json"
        save_table(acs_tract_df, acs_tract_csv, acs_tract_json)
        outputs["acs_tract_profile_csv"] = str(acs_tract_csv)

        acs_ts_df = fetch_acs_county_timeseries(
            session,
            api_key,
            selected_acs_start_year,
            selected_acs_end_year,
        )
        acs_ts_csv = paths.processed_dir / "acs_county_timeseries.csv"
        acs_ts_json = paths.processed_dir / "acs_county_timeseries.json"
        save_table(acs_ts_df, acs_ts_csv, acs_ts_json)
        outputs["acs_county_timeseries_csv"] = str(acs_ts_csv)

        pl_county_df = fetch_decennial_pl_county(session, api_key)
        pl_county_csv = paths.processed_dir / "decennial_pl_county.csv"
        pl_county_json = paths.processed_dir / "decennial_pl_county.json"
        save_table(pl_county_df, pl_county_csv, pl_county_json)
        outputs["decennial_pl_county_csv"] = str(pl_county_csv)

        pl_vtd_df = fetch_decennial_pl_vtd(session, api_key)
        pl_vtd_csv = paths.processed_dir / "decennial_pl_vtd.csv"
        pl_vtd_json = paths.processed_dir / "decennial_pl_vtd.json"
        save_table(pl_vtd_df, pl_vtd_csv, pl_vtd_json)
        outputs["decennial_pl_vtd_csv"] = str(pl_vtd_csv)

        cbp_df = fetch_cbp_county_naics(session, api_key, selected_cbp_year)
        cbp_csv = paths.processed_dir / "cbp_county_naics.csv"
        cbp_json = paths.processed_dir / "cbp_county_naics.json"
        save_table(cbp_df, cbp_csv, cbp_json)
        outputs["cbp_county_naics_csv"] = str(cbp_csv)

        pep_df = fetch_pep_population_timeseries(session, api_key)
        pep_csv = paths.processed_dir / "pep_county_timeseries.csv"
        pep_json = paths.processed_dir / "pep_county_timeseries.json"
        save_table(pep_df, pep_csv, pep_json)
        outputs["pep_county_timeseries_csv"] = str(pep_csv)

        land_water = fetch_gazetteer_land_water(session)
        land_water_json = paths.processed_dir / "gazetteer_land_water.json"
        save_json(land_water, land_water_json)
        outputs["gazetteer_land_water_json"] = str(land_water_json)

        profile_df = build_putnam_county_profile(acs_county_df, pl_county_df, pep_df, land_water)
        profile_csv = paths.processed_dir / "putnam_county_profile.csv"
        profile_json = paths.processed_dir / "putnam_county_profile.json"
        save_table(profile_df, profile_csv, profile_json)
        outputs["putnam_county_profile_csv"] = str(profile_csv)

        pep_latest_in_pull = int(pep_df.sort_values("pep_year").iloc[-1]["pep_year"]) if not pep_df.empty else None
        selected_years = {
            "acs5": selected_acs_year,
            "acs5_timeseries_start": selected_acs_start_year,
            "acs5_timeseries_end": selected_acs_end_year,
            "cbp": selected_cbp_year,
            "pep_population_latest_in_pull": pep_latest_in_pull,
            "decennial_pl": 2020,
        }

        freshness_report = build_freshness_report(latest_years=latest_years, selected_years=selected_years)
        freshness_path = paths.metadata_dir / "data_freshness_report.json"
        save_json(freshness_report, freshness_path)
        outputs["data_freshness_report_json"] = str(freshness_path)

        accuracy_report = build_accuracy_validation_report(
            session=session,
            api_key=api_key,
            acs_year=selected_acs_year,
            acs_county_df=acs_county_df,
            acs_tract_df=acs_tract_df,
            pl_county_df=pl_county_df,
            pl_vtd_df=pl_vtd_df,
            cbp_df=cbp_df,
            pep_df=pep_df,
            latest_years=latest_years,
            selected_years=selected_years,
        )
        accuracy_path = paths.metadata_dir / "data_accuracy_validation.json"
        save_json(accuracy_report, accuracy_path)
        outputs["data_accuracy_validation_json"] = str(accuracy_path)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "county_name": COUNTY_NAME,
        "state_fips": STATE_FIPS,
        "county_fips": COUNTY_FIPS,
        "output_dir": str(paths.base_dir),
        "outputs": outputs,
    }
    manifest_path = paths.metadata_dir / "run_manifest.json"
    save_json(manifest, manifest_path)
    logger.info("Pipeline completed. Manifest: %s", manifest_path)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Putnam County, TN Census data gathering pipeline."
    )
    parser.add_argument("--output-dir", default="data-output/analytics/census", help="Base output directory")
    parser.add_argument(
        "--acs-year",
        type=int,
        default=None,
        help="ACS year for county/tract pulls. Default: latest available ACS 5-year year.",
    )
    parser.add_argument("--acs-start-year", type=int, default=2010, help="ACS trend start year")
    parser.add_argument(
        "--acs-end-year",
        type=int,
        default=None,
        help="ACS trend end year. Default: latest available ACS 5-year year.",
    )
    parser.add_argument(
        "--cbp-year",
        type=int,
        default=None,
        help="County Business Patterns year. Default: latest available CBP year.",
    )
    parser.add_argument("--max-discovery-datasets", type=int, default=None, help="Limit dataset discovery scan")
    parser.add_argument("--probe-putnam", action="store_true", help="Probe Putnam accessibility for county-capable datasets")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip metadata discovery/inventory")
    parser.add_argument("--skip-core", action="store_true", help="Skip core Putnam data extraction")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    run_pipeline(args)


if __name__ == "__main__":
    main()
