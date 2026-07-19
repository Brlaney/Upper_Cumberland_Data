#!/usr/bin/env python3
"""
Batch-run county-scoped census pulls for a regional manifest and combine the outputs.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .combine import combine_region_outputs
from .county_pipeline import discover_latest_years, run_county_pipeline
from .region_dashboard import build_region_dashboard
from .manifest import build_county_output_dir, build_region_output_dir, load_region_manifest, select_counties
from .pipeline import configure_logging, get_session, load_api_key, save_json, save_table
from .region_charts import build_region_charts
from .region_maps import build_region_map_assets


def run_batch(args: argparse.Namespace) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    output_root = Path(args.output_root)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    counties = select_counties(region, args.county_slugs)
    session = get_session()
    api_key = load_api_key()
    latest_years = discover_latest_years(session)

    selected_years = {
        "acs5": args.acs_year if args.acs_year is not None else latest_years.get("acs5"),
        "acs5_timeseries_start": args.acs_start_year,
        "acs5_timeseries_end": args.acs_end_year if args.acs_end_year is not None else latest_years.get("acs5"),
        "cbp": args.cbp_year if args.cbp_year is not None else latest_years.get("cbp"),
        "decennial_pl": 2020,
    }

    status_rows: List[Dict[str, Any]] = []
    county_manifests: Dict[str, Dict[str, Any]] = {}
    for county in counties:
        try:
            logger.info("[%s] Running county census pipeline...", county.slug)
            manifest = run_county_pipeline(
                county,
                output_dir=build_county_output_dir(output_root, county),
                api_key=api_key,
                session=session,
                acs_year=selected_years["acs5"],
                acs_start_year=args.acs_start_year,
                acs_end_year=selected_years["acs5_timeseries_end"],
                cbp_year=selected_years["cbp"],
                latest_years=latest_years,
            )
            county_manifests[county.slug] = manifest
            status_rows.append(
                {
                    **county.to_dict(),
                    "status": "pass",
                    "output_dir": str(build_county_output_dir(output_root, county)),
                }
            )
        except Exception as exc:
            logger.exception("[%s] County pipeline failed", county.slug)
            status_rows.append(
                {
                    **county.to_dict(),
                    "status": "fail",
                    "error": str(exc),
                    "output_dir": str(build_county_output_dir(output_root, county)),
                }
            )

    region_dir = build_region_output_dir(output_root, region.region_slug)
    metadata_dir = region_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    status_df = pd.DataFrame(status_rows)
    status_path = metadata_dir / "county_run_status.csv"
    save_table(status_df, status_path, status_path.with_suffix(".json"))

    combined_manifest: Dict[str, Any] = {}
    chart_outputs: Dict[str, str] = {}
    map_outputs: Dict[str, str] = {}
    dashboard_outputs: Dict[str, str] = {}
    successful_slugs = [row["slug"] for row in status_rows if row["status"] == "pass"]
    if not args.skip_combine and successful_slugs:
        combined_manifest = combine_region_outputs(region, output_root=output_root, county_slugs=successful_slugs)
        if not args.skip_charts:
            chart_outputs = build_region_charts(region.region_slug, output_root)
        if not args.skip_maps:
            map_outputs = build_region_map_assets(region, output_root, allow_downloads=True)
        if not args.skip_dashboard:
            dashboard_outputs = build_region_dashboard(region.region_slug, output_root)

    batch_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "region_slug": region.region_slug,
        "requested_counties": [county.slug for county in counties],
        "latest_available_years": latest_years,
        "selected_years": selected_years,
        "county_status_summary": {
            "pass": sum(1 for row in status_rows if row["status"] == "pass"),
            "fail": sum(1 for row in status_rows if row["status"] == "fail"),
        },
        "county_manifests": {slug: manifest.get("output_dir") for slug, manifest in county_manifests.items()},
        "combined_manifest": combined_manifest.get("outputs", {}),
        "chart_outputs": chart_outputs,
        "map_outputs": map_outputs,
        "dashboard_outputs": dashboard_outputs,
    }
    batch_manifest_path = metadata_dir / "batch_manifest.json"
    save_json(batch_manifest, batch_manifest_path)
    return batch_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the regional Upper Cumberland census batch.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--region-slug", default=None, help="Optional region override.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--county-slugs", nargs="*", default=None, help="Optional subset of county slugs.")
    parser.add_argument("--acs-year", type=int, default=None, help="ACS year. Default: latest available.")
    parser.add_argument("--acs-start-year", type=int, default=2010, help="ACS county trend start year.")
    parser.add_argument("--acs-end-year", type=int, default=None, help="ACS county trend end year. Default: latest available.")
    parser.add_argument("--cbp-year", type=int, default=None, help="CBP year. Default: latest available.")
    parser.add_argument("--skip-combine", action="store_true", help="Skip regional combined outputs.")
    parser.add_argument("--skip-charts", action="store_true", help="Skip regional chart outputs.")
    parser.add_argument("--skip-maps", action="store_true", help="Skip regional blank outline map assets.")
    parser.add_argument("--skip-dashboard", action="store_true", help="Skip regional dashboard output.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    manifest = run_batch(args)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    print(build_region_output_dir(Path(args.output_root), region.region_slug) / "metadata" / "batch_manifest.json")
    print(f"County passes: {manifest['county_status_summary']['pass']}")


if __name__ == "__main__":
    main()
