#!/usr/bin/env python3
"""
Transparent county outline asset generation for Upper Cumberland regional graphics.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt

from ..geo import download_cached, require_geopandas
from .manifest import RegionManifest, build_region_output_dir, load_region_manifest
from .pipeline import configure_logging

COUNTY_TIGER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/COUNTY/tl_2024_us_county.zip"


def load_region_county_geometry(
    region: RegionManifest,
    *,
    cache_dir: Path = Path("data/cache/census_geography"),
    allow_downloads: bool = True,
):
    gpd = require_geopandas()
    zip_path = download_cached(
        url=COUNTY_TIGER_URL,
        cache_path=cache_dir / "tl_2024_us_county.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}")
    required = {"STATEFP", "COUNTYFP", "GEOID", "NAME", "geometry"}
    missing = required.difference(gdf.columns)
    if missing:
        raise ValueError(f"Unexpected county geometry schema; missing columns: {sorted(missing)}")

    wanted_geoids = {county.county_geoid for county in region.counties}
    county_meta = {county.county_geoid: county.to_dict() for county in region.counties}

    gdf = gdf.loc[gdf["GEOID"].astype(str).isin(wanted_geoids)].copy()
    if gdf.empty:
        raise ValueError(f"No county geometry found for region {region.region_slug}.")

    gdf["county_geoid"] = gdf["GEOID"].astype(str)
    gdf["county_name"] = gdf["county_geoid"].map(lambda geoid: county_meta[geoid]["county_name"])
    gdf["county_slug"] = gdf["county_geoid"].map(lambda geoid: county_meta[geoid]["slug"])
    gdf["region_slug"] = gdf["county_geoid"].map(lambda geoid: county_meta[geoid]["region_slug"])
    gdf["state_fips"] = gdf["county_geoid"].map(lambda geoid: county_meta[geoid]["state_fips"])
    gdf["county_fips"] = gdf["county_geoid"].map(lambda geoid: county_meta[geoid]["county_fips"])
    gdf = gdf.to_crs(epsg=3857).sort_values("county_name").reset_index(drop=True)
    return gdf


def build_region_map_assets(
    region: RegionManifest,
    output_root: Path,
    *,
    allow_downloads: bool = True,
) -> Dict[str, str]:
    region_dir = build_region_output_dir(output_root, region.region_slug)
    graphs_dir = region_dir / "graphs"
    county_dir = graphs_dir / "blank_county_outlines"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    county_dir.mkdir(parents=True, exist_ok=True)

    county_gdf = load_region_county_geometry(region, allow_downloads=allow_downloads)
    outputs: Dict[str, str] = {}

    combined_base = graphs_dir / f"{region.region_slug}_county_outlines_blank"
    _plot_outlines(
        county_gdf,
        combined_base,
        formats=("png", "svg"),
        linewidth=1.8,
        padding_ratio=0.04,
        figure_size=(10.5, 7.0),
    )
    outputs["upper_cumberland_county_outlines_blank_png"] = str(combined_base.with_suffix(".png"))
    outputs["upper_cumberland_county_outlines_blank_svg"] = str(combined_base.with_suffix(".svg"))

    for county in region.counties:
        county_geom = county_gdf.loc[county_gdf["county_slug"] == county.slug].copy()
        base = county_dir / f"{county.slug}_county_outline_blank"
        _plot_outlines(
            county_geom,
            base,
            formats=("png", "svg"),
            linewidth=2.2,
            padding_ratio=0.08,
            figure_size=(6.5, 6.5),
        )
        outputs[f"{county.slug}_county_outline_blank_png"] = str(base.with_suffix(".png"))
        outputs[f"{county.slug}_county_outline_blank_svg"] = str(base.with_suffix(".svg"))

    return outputs


def _plot_outlines(
    county_gdf,
    base_path: Path,
    *,
    formats: Iterable[str],
    linewidth: float,
    padding_ratio: float,
    figure_size: tuple[float, float],
) -> None:
    fig, ax = plt.subplots(figsize=figure_size)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    county_gdf.plot(
        ax=ax,
        facecolor="none",
        edgecolor="#101828",
        linewidth=linewidth,
        antialiased=True,
    )

    xmin, ymin, xmax, ymax = county_gdf.total_bounds
    dx = xmax - xmin
    dy = ymax - ymin
    pad_x = dx * padding_ratio if dx else 1.0
    pad_y = dy * padding_ratio if dy else 1.0
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")

    _save_transparent(fig, base_path, formats)


def _save_transparent(fig: plt.Figure, base_path: Path, formats: Iterable[str]) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0)
    stem = base_path.with_suffix("")
    for fmt in formats:
        fig.savefig(
            stem.with_suffix(f".{fmt}"),
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
        )
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Upper Cumberland transparent county outline assets.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--region-slug", default=None, help="Optional region override.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--allow-downloads", action="store_true", help="Allow downloading missing TIGER county geometry.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    outputs = build_region_map_assets(region, Path(args.output_root), allow_downloads=args.allow_downloads)
    for key in sorted(outputs):
        print(f"{key}: {outputs[key]}")


if __name__ == "__main__":
    main()
