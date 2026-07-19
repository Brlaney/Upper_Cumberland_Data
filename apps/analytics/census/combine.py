#!/usr/bin/env python3
"""
Combine per-county census outputs into regional comparison datasets.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .manifest import (
    RegionManifest,
    build_county_output_dir,
    build_region_output_dir,
    load_region_manifest,
    select_counties,
)
from .pipeline import configure_logging, save_json, save_table


TABLE_FILES = [
    "acs_county_summary",
    "acs_tract_profile",
    "acs_county_timeseries",
    "decennial_pl_county",
    "cbp_county_naics",
    "pep_county_timeseries",
    "county_profile",
]


def combine_region_outputs(
    region: RegionManifest,
    *,
    output_root: Path,
    county_slugs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    counties = select_counties(region, county_slugs)
    region_dir = build_region_output_dir(output_root, region.region_slug)
    combined_dir = region_dir / "combined"
    metadata_dir = region_dir / "metadata"
    combined_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    outputs: Dict[str, str] = {}
    table_reports: Dict[str, Any] = {}

    for stem in TABLE_FILES:
        frames: List[pd.DataFrame] = []
        missing_counties: List[str] = []
        source_paths: List[str] = []
        for county in counties:
            path = build_county_output_dir(output_root, county) / "processed" / f"{stem}.csv"
            if not path.exists():
                missing_counties.append(county.slug)
                continue
            df = pd.read_csv(path)
            if df.empty:
                missing_counties.append(county.slug)
                continue
            frames.append(df)
            source_paths.append(str(path))

        if not frames:
            table_reports[stem] = {"row_count": 0, "county_count": 0, "missing_counties": missing_counties}
            continue

        combined = pd.concat(frames, ignore_index=True)
        out_csv = combined_dir / f"{stem}_all.csv"
        save_table(combined, out_csv, out_csv.with_suffix(".json"))
        outputs[f"{stem}_all_csv"] = str(out_csv)
        table_reports[stem] = {
            "row_count": int(len(combined)),
            "county_count": int(combined["county_geoid"].astype(str).nunique()) if "county_geoid" in combined.columns else len(frames),
            "missing_counties": missing_counties,
            "source_paths": source_paths,
        }

    gazetteer_rows: List[Dict[str, Any]] = []
    missing_gazetteer: List[str] = []
    for county in counties:
        path = build_county_output_dir(output_root, county) / "processed" / "gazetteer_land_water.json"
        if not path.exists():
            missing_gazetteer.append(county.slug)
            continue
        gazetteer_rows.append(pd.read_json(path, typ="series").to_dict())
    if gazetteer_rows:
        gazetteer_df = pd.DataFrame(gazetteer_rows)
        out_csv = combined_dir / "gazetteer_land_water_all.csv"
        save_table(gazetteer_df, out_csv, out_csv.with_suffix(".json"))
        outputs["gazetteer_land_water_all_csv"] = str(out_csv)
        table_reports["gazetteer_land_water"] = {
            "row_count": int(len(gazetteer_df)),
            "county_count": int(gazetteer_df["county_geoid"].astype(str).nunique()),
            "missing_counties": missing_gazetteer,
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "region_slug": region.region_slug,
        "requested_counties": [county.slug for county in counties],
        "outputs": outputs,
        "tables": table_reports,
    }
    manifest_path = metadata_dir / "combined_manifest.json"
    save_json(manifest, manifest_path)
    outputs["combined_manifest_json"] = str(manifest_path)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine county-scoped census outputs into regional datasets.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--region-slug", default=None, help="Optional region override.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--county-slugs", nargs="*", default=None, help="Optional subset of county slugs to combine.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    manifest = combine_region_outputs(region, output_root=Path(args.output_root), county_slugs=args.county_slugs)
    print(build_region_output_dir(Path(args.output_root), region.region_slug) / "metadata" / "combined_manifest.json")
    print(f"Combined tables: {sorted(manifest['outputs'])}")


if __name__ == "__main__":
    main()
