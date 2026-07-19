#!/usr/bin/env python3
"""
Generalized county-scoped census pipeline for regional batch use.
"""

from __future__ import annotations

import argparse
import io
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import certifi
import pandas as pd
import requests

from .manifest import CountySpec, build_county_output_dir, load_region_manifest
from .pipeline import (
    PipelinePaths,
    _build_query_params,
    build_paths,
    census_query,
    coerce_numeric,
    configure_logging,
    discover_latest_year_for_pattern,
    discover_pep_population_years,
    get_session,
    load_api_key,
    request_json,
    rows_to_df,
    save_json,
    save_table,
)


def discover_latest_years(session: requests.Session) -> Dict[str, Optional[int]]:
    pep_years_available = discover_pep_population_years(session)
    return {
        "acs5": discover_latest_year_for_pattern(session, r"(\d{4})/acs/acs5"),
        "cbp": discover_latest_year_for_pattern(session, r"(\d{4})/cbp"),
        "pep_population": max(pep_years_available) if pep_years_available else None,
        "decennial_pl": 2020,
    }


def fetch_acs_county_summary(
    session: requests.Session, api_key: str, acs_year: int, county: CountySpec
) -> pd.DataFrame:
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
        geography={"for": f"county:{county.county_fips}", "in": f"state:{county.state_fips}"},
    )
    df.rename(columns=vars_map, inplace=True)
    df = coerce_numeric(df, exclude={"NAME", "state", "county"})
    df["acs_year"] = acs_year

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

    return _attach_county_identity(df, county)


def fetch_acs_tract_profile(
    session: requests.Session, api_key: str, acs_year: int, county: CountySpec
) -> pd.DataFrame:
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
        geography={"for": "tract:*", "in": [f"state:{county.state_fips}", f"county:{county.county_fips}"]},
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

    return _attach_county_identity(df, county)


def fetch_acs_county_timeseries(
    session: requests.Session, api_key: str, start_year: int, end_year: int, county: CountySpec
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
                geography={"for": f"county:{county.county_fips}", "in": f"state:{county.state_fips}"},
            )
            df.rename(columns=vars_map, inplace=True)
            df["acs_year"] = year
            rows.append(df)
        except Exception as exc:
            logger.debug("[%s] Skipping ACS %s due to error: %s", county.slug, year, exc)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out = coerce_numeric(out, exclude={"NAME", "state", "county"})
    if {"labor_force", "unemployed"}.issubset(out.columns):
        out["unemployment_rate_pct"] = (out["unemployed"] / out["labor_force"]) * 100.0
    if {"poverty_count", "total_population"}.issubset(out.columns):
        out["poverty_rate_pct"] = (out["poverty_count"] / out["total_population"]) * 100.0
    out = out.sort_values("acs_year").reset_index(drop=True)
    return _attach_county_identity(out, county)


def fetch_decennial_pl_county(session: requests.Session, api_key: str, county: CountySpec) -> pd.DataFrame:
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
        geography={"for": f"county:{county.county_fips}", "in": f"state:{county.state_fips}"},
    )
    df.rename(columns=vars_map, inplace=True)
    df = coerce_numeric(df, exclude={"NAME", "state", "county"})
    return _attach_county_identity(df, county)


def fetch_cbp_county_naics(
    session: requests.Session, api_key: str, cbp_year: int, county: CountySpec
) -> pd.DataFrame:
    base_url = f"https://api.census.gov/data/{cbp_year}/cbp"
    params = {
        "get": "NAME,NAICS2017,NAICS2017_LABEL,ESTAB,EMP,PAYANN",
        "for": f"county:{county.county_fips}",
        "in": f"state:{county.state_fips}",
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
    return _attach_county_identity(df, county)


def fetch_pep_population_timeseries(session: requests.Session, api_key: str, county: CountySpec) -> pd.DataFrame:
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
                pop_candidates = [key for key in variables.keys() if str(key).startswith("POP_")]
                pop_var = sorted(pop_candidates)[-1] if pop_candidates else "POP"
            name_var = "NAME" if "NAME" in variables else ("GEONAME" if "GEONAME" in variables else "NAME")
        except Exception:
            name_var, pop_var = "NAME", "POP"

        params = {
            "get": f"{name_var},{pop_var}",
            "for": f"county:{county.county_fips}",
            "in": f"state:{county.state_fips}",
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
            logger.debug("[%s] Skipping PEP %s due to error: %s", county.slug, year, exc)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out = coerce_numeric(out, exclude={"NAME", "state", "county"})
    out = out.sort_values("pep_year").reset_index(drop=True)
    return _attach_county_identity(out, county)


def fetch_gazetteer_land_water(session: requests.Session, county: CountySpec) -> Dict[str, Any]:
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

    rec = gaz.loc[gaz["GEOID"] == county.county_geoid]
    if rec.empty:
        raise RuntimeError(f"Could not find Gazetteer GEOID={county.county_geoid}")
    land_m2 = int(rec.iloc[0]["ALAND"])
    water_m2 = int(rec.iloc[0]["AWATER"])
    return {
        **county.to_dict(),
        "land_area_m2": land_m2,
        "water_area_m2": water_m2,
        "land_area_km2": land_m2 / 1_000_000.0,
        "water_area_km2": water_m2 / 1_000_000.0,
    }


def build_county_profile(
    county: CountySpec,
    acs_county_df: pd.DataFrame,
    pl_county_df: pd.DataFrame,
    pep_df: pd.DataFrame,
    land_water: Dict[str, Any],
) -> pd.DataFrame:
    if acs_county_df.empty:
        return pd.DataFrame()

    row = acs_county_df.iloc[0].to_dict()
    row.update({f"gazetteer_{key}": value for key, value in land_water.items()})
    if "total_population" in row and land_water.get("land_area_km2"):
        row["population_density_per_km2"] = row["total_population"] / land_water["land_area_km2"]

    if not pl_county_df.empty:
        for key, value in pl_county_df.iloc[0].to_dict().items():
            if key in {"NAME", "state", "county"}:
                continue
            row[key] = value

    if not pep_df.empty:
        pep_latest = pep_df.sort_values("pep_year").iloc[-1].to_dict()
        row["pep_latest_year"] = pep_latest.get("pep_year")
        row["pep_latest_population"] = pep_latest.get("POP")

    return _attach_county_identity(pd.DataFrame([row]), county)


def build_freshness_report(
    county: CountySpec, latest_years: Dict[str, Optional[int]], selected_years: Dict[str, Optional[int]]
) -> Dict[str, Any]:
    up_to_date_flags = {}
    for key in ("acs5", "cbp"):
        up_to_date_flags[key] = bool(latest_years.get(key) and latest_years.get(key) == selected_years.get(key))
    up_to_date_flags["pep_population"] = bool(
        latest_years.get("pep_population")
        and latest_years.get("pep_population") == selected_years.get("pep_population_latest_in_pull")
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "county": county.to_dict(),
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
    }


def build_accuracy_validation_report(
    county: CountySpec,
    session: requests.Session,
    api_key: str,
    acs_year: int,
    acs_county_df: pd.DataFrame,
    acs_tract_df: pd.DataFrame,
    pl_county_df: pd.DataFrame,
    cbp_df: pd.DataFrame,
    pep_df: pd.DataFrame,
    latest_years: Dict[str, Optional[int]],
    selected_years: Dict[str, Optional[int]],
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    checks.append(
        _check(
            "pass" if len(acs_county_df) == 1 else "fail",
            "acs_county_single_row",
            "ACS county summary should contain exactly one row.",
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

    if "tract_geoid" in acs_tract_df.columns and not acs_tract_df.empty:
        uniq = int(acs_tract_df["tract_geoid"].nunique(dropna=True))
        valid_prefix = bool(acs_tract_df["tract_geoid"].astype(str).str.startswith(county.county_geoid).all())
        checks.append(
            _check(
                "pass" if uniq == len(acs_tract_df) else "warn",
                "acs_tract_unique_geoid",
                "Tract GEOIDs should be unique.",
                {"unique_tract_geoids": uniq, "row_count": int(len(acs_tract_df))},
            )
        )
        checks.append(
            _check(
                "pass" if valid_prefix else "fail",
                "acs_tract_county_prefix",
                "All tract GEOIDs should belong to the requested county.",
                {"county_geoid": county.county_geoid},
            )
        )

    checks.append(
        _check(
            "pass" if len(pl_county_df) == 1 else "fail",
            "pl_county_single_row",
            "Decennial county summary should contain exactly one row.",
            {"row_count": int(len(pl_county_df))},
        )
    )
    checks.append(
        _check(
            "pass" if len(cbp_df) > 0 else "warn",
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

    try:
        payload = request_json(
            session,
            f"https://api.census.gov/data/{acs_year}/acs/acs5",
            params=_build_query_params(
                ["NAME", "B01003_001E", "B19013_001E"],
                api_key,
                {"for": f"county:{county.county_fips}", "in": f"state:{county.state_fips}"},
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
            checks.append(
                _check(
                    "pass" if saved_pop == live_pop and saved_income == live_income else "fail",
                    "acs_requery_match",
                    "Re-queried ACS values should match saved outputs.",
                    {
                        "saved_total_population": saved_pop,
                        "live_total_population": live_pop,
                        "saved_median_household_income": saved_income,
                        "live_median_household_income": live_income,
                    },
                )
            )
    except Exception as exc:
        checks.append(_check("warn", "acs_requery_match", "Unable to complete ACS re-query.", {"error": str(exc)}))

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
                    "ACS and latest PEP population should be reasonably close.",
                    {
                        "acs_population": acs_pop,
                        "pep_population_latest": pep_pop,
                        "pep_latest_year": int(pep_latest.get("pep_year")),
                        "absolute_gap_pct": gap_pct,
                    },
                )
            )
    except Exception as exc:
        checks.append(_check("warn", "acs_vs_pep_population_gap", "Could not compare ACS vs PEP.", {"error": str(exc)}))

    summary = {"pass": 0, "warn": 0, "fail": 0}
    for check in checks:
        summary[check["status"]] = summary.get(check["status"], 0) + 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "county": county.to_dict(),
        "selected_years": selected_years,
        "latest_available_years": latest_years,
        "checks": checks,
        "summary": summary,
        "all_checks_passed": summary.get("fail", 0) == 0,
    }


def run_county_pipeline(
    county: CountySpec,
    *,
    output_dir: Path,
    api_key: Optional[str] = None,
    session: Optional[requests.Session] = None,
    acs_year: Optional[int] = None,
    acs_start_year: int = 2010,
    acs_end_year: Optional[int] = None,
    cbp_year: Optional[int] = None,
    latest_years: Optional[Dict[str, Optional[int]]] = None,
) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    paths: PipelinePaths = build_paths(str(output_dir))
    api_key = load_api_key() if api_key is None else api_key
    session = get_session() if session is None else session
    latest_years = latest_years or discover_latest_years(session)

    selected_acs_year = acs_year if acs_year is not None else latest_years.get("acs5")
    selected_acs_end_year = acs_end_year if acs_end_year is not None else latest_years.get("acs5")
    selected_cbp_year = cbp_year if cbp_year is not None else latest_years.get("cbp")

    if selected_acs_year is None:
        raise RuntimeError(f"[{county.slug}] Could not determine ACS 5-year vintage.")
    if selected_acs_end_year is None:
        raise RuntimeError(f"[{county.slug}] Could not determine ACS trend end year.")
    if selected_cbp_year is None:
        raise RuntimeError(f"[{county.slug}] Could not determine CBP vintage.")
    if acs_start_year > selected_acs_end_year:
        raise ValueError(f"ACS start year ({acs_start_year}) cannot exceed end year ({selected_acs_end_year}).")

    logger.info(
        "[%s] Selected vintages: ACS cross-sectional=%s, ACS trend=%s-%s, CBP=%s",
        county.slug,
        selected_acs_year,
        acs_start_year,
        selected_acs_end_year,
        selected_cbp_year,
    )

    outputs: Dict[str, str] = {}

    acs_county_df = fetch_acs_county_summary(session, api_key, selected_acs_year, county)
    acs_county_csv = paths.processed_dir / "acs_county_summary.csv"
    save_table(acs_county_df, acs_county_csv, acs_county_csv.with_suffix(".json"))
    outputs["acs_county_summary_csv"] = str(acs_county_csv)

    acs_tract_df = fetch_acs_tract_profile(session, api_key, selected_acs_year, county)
    acs_tract_csv = paths.processed_dir / "acs_tract_profile.csv"
    save_table(acs_tract_df, acs_tract_csv, acs_tract_csv.with_suffix(".json"))
    outputs["acs_tract_profile_csv"] = str(acs_tract_csv)

    acs_ts_df = fetch_acs_county_timeseries(session, api_key, acs_start_year, selected_acs_end_year, county)
    acs_ts_csv = paths.processed_dir / "acs_county_timeseries.csv"
    save_table(acs_ts_df, acs_ts_csv, acs_ts_csv.with_suffix(".json"))
    outputs["acs_county_timeseries_csv"] = str(acs_ts_csv)

    pl_county_df = fetch_decennial_pl_county(session, api_key, county)
    pl_county_csv = paths.processed_dir / "decennial_pl_county.csv"
    save_table(pl_county_df, pl_county_csv, pl_county_csv.with_suffix(".json"))
    outputs["decennial_pl_county_csv"] = str(pl_county_csv)

    cbp_df = fetch_cbp_county_naics(session, api_key, selected_cbp_year, county)
    cbp_csv = paths.processed_dir / "cbp_county_naics.csv"
    save_table(cbp_df, cbp_csv, cbp_csv.with_suffix(".json"))
    outputs["cbp_county_naics_csv"] = str(cbp_csv)

    pep_df = fetch_pep_population_timeseries(session, api_key, county)
    pep_csv = paths.processed_dir / "pep_county_timeseries.csv"
    save_table(pep_df, pep_csv, pep_csv.with_suffix(".json"))
    outputs["pep_county_timeseries_csv"] = str(pep_csv)

    land_water = fetch_gazetteer_land_water(session, county)
    land_water_json = paths.processed_dir / "gazetteer_land_water.json"
    save_json(land_water, land_water_json)
    outputs["gazetteer_land_water_json"] = str(land_water_json)

    profile_df = build_county_profile(county, acs_county_df, pl_county_df, pep_df, land_water)
    profile_csv = paths.processed_dir / "county_profile.csv"
    save_table(profile_df, profile_csv, profile_csv.with_suffix(".json"))
    outputs["county_profile_csv"] = str(profile_csv)

    pep_latest_in_pull = int(pep_df.sort_values("pep_year").iloc[-1]["pep_year"]) if not pep_df.empty else None
    selected_years = {
        "acs5": selected_acs_year,
        "acs5_timeseries_start": acs_start_year,
        "acs5_timeseries_end": selected_acs_end_year,
        "cbp": selected_cbp_year,
        "pep_population_latest_in_pull": pep_latest_in_pull,
        "decennial_pl": 2020,
    }

    freshness_report = build_freshness_report(county, latest_years=latest_years, selected_years=selected_years)
    freshness_path = paths.metadata_dir / "data_freshness_report.json"
    save_json(freshness_report, freshness_path)
    outputs["data_freshness_report_json"] = str(freshness_path)

    accuracy_report = build_accuracy_validation_report(
        county=county,
        session=session,
        api_key=api_key,
        acs_year=selected_acs_year,
        acs_county_df=acs_county_df,
        acs_tract_df=acs_tract_df,
        pl_county_df=pl_county_df,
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
        "county": county.to_dict(),
        "output_dir": str(paths.base_dir),
        "selected_years": selected_years,
        "latest_available_years": latest_years,
        "outputs": outputs,
    }
    manifest_path = paths.metadata_dir / "run_manifest.json"
    save_json(manifest, manifest_path)
    logger.info("[%s] County pipeline completed. Manifest: %s", county.slug, manifest_path)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="County-scoped census pipeline for regional runs.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--county-slug", default=None, help="County slug from the manifest.")
    parser.add_argument("--county-fips", default=None, help="County FIPS for direct runs outside the manifest.")
    parser.add_argument("--county-name", default=None, help="County name for direct runs outside the manifest.")
    parser.add_argument("--state-fips", default="47", help="State FIPS for direct runs outside the manifest.")
    parser.add_argument("--slug", default=None, help="Slug for direct runs outside the manifest.")
    parser.add_argument("--region-slug", default=None, help="Optional region override for direct runs.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--acs-year", type=int, default=None, help="ACS year. Default: latest available.")
    parser.add_argument("--acs-start-year", type=int, default=2010, help="ACS county trend start year.")
    parser.add_argument("--acs-end-year", type=int, default=None, help="ACS county trend end year. Default: latest available.")
    parser.add_argument("--cbp-year", type=int, default=None, help="CBP year. Default: latest available.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    county = _resolve_county(args)
    output_root = Path(args.output_root)
    manifest = run_county_pipeline(
        county,
        output_dir=build_county_output_dir(output_root, county),
        acs_year=args.acs_year,
        acs_start_year=args.acs_start_year,
        acs_end_year=args.acs_end_year,
        cbp_year=args.cbp_year,
    )
    print(Path(manifest["output_dir"]) / "metadata" / "run_manifest.json")


def _attach_county_identity(df: pd.DataFrame, county: CountySpec) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    identity = [
        ("county_name", county.county_name),
        ("county_geoid", county.county_geoid),
        ("county_fips", county.county_fips),
        ("state_fips", county.state_fips),
        ("county_slug", county.slug),
        ("region_slug", county.region_slug),
    ]
    for column, value in reversed(identity):
        if column in out.columns:
            out[column] = out[column].fillna(value)
        else:
            out.insert(0, column, value)
    return out


def _check(status: str, check_id: str, message: str, details: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": check_id, "status": status, "message": message, "details": details}


def _resolve_county(args: argparse.Namespace) -> CountySpec:
    manifest_path = Path(args.county_manifest)
    if manifest_path.exists() and (args.county_slug or args.county_fips):
        region = load_region_manifest(manifest_path)
        if args.county_slug:
            for county in region.counties:
                if county.slug == args.county_slug:
                    return county
        if args.county_fips:
            county_fips = str(args.county_fips).zfill(3)
            for county in region.counties:
                if county.county_fips == county_fips:
                    return county
        raise ValueError(f"County not found in manifest: slug={args.county_slug} county_fips={args.county_fips}")

    if args.county_name and args.county_fips:
        return CountySpec(
            county_name=args.county_name,
            slug=args.slug or args.county_name.lower().replace(" county", "").replace(" ", "_"),
            state_fips=str(args.state_fips).zfill(2),
            county_fips=str(args.county_fips).zfill(3),
            region_slug=args.region_slug or "direct_run",
        )

    raise ValueError("Provide --county-slug or --county-fips with a manifest, or explicit --county-name/--county-fips.")


if __name__ == "__main__":
    main()
