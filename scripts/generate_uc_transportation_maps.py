"""
Summary:
- Render a suite of transportation maps (SVG + PNG) for the 14-county Upper
  Cumberland region, plus ranked CSVs of the busiest road segments.

Data sources (all downloaded once and cached under data/cache/):
  1. TIGER 2024 PRISECROADS (TN)  - interstates, US highways, state routes
  2. TIGER 2024 RAILS (national)  - active rail lines, clipped to the region
  3. TIGER 2024 POINTLM (TN)      - airports/airfields (MTFCC K2451)
  4. TIGER 2024 PLACE (TN)        - city label points
  5. Census cartographic county boundaries (cb_2023, 500k)
  6. TDOT "Traffic Lines" ArcGIS FeatureServer - segment-level Annual Average
     Daily Traffic (AADT, 2024), FHWA functional class, truck shares, VMT.
     https://services2.arcgis.com/nf3p7v7Zy4fTOh6M/arcgis/rest/services/Traffic_Lines/FeatureServer/0

Outputs (under data-output/analytics/transportation/upper_cumberland/):
  graphs/uc_highway_network.{svg,png}      - federal + state highway network
  graphs/uc_functional_class.{svg,png}     - FHWA functional classification
  graphs/uc_rail_airports.{svg,png}        - railways + airports
  graphs/uc_aadt.{svg,png}                 - region-wide AADT (2024)
  graphs/putnam_aadt.{svg,png}             - Putnam County AADT zoom
  analysis/uc_top_aadt_segments.csv        - busiest segments region-wide
  analysis/uc_county_traffic_summary.csv   - per-county traffic summary
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.analytics.geo import download_cached, require_geopandas  # noqa: E402

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
MANIFEST = ROOT / "data" / "json" / "upper_cumberland_counties.json"
OUT_DIR = ROOT / "data-output" / "analytics" / "transportation" / "upper_cumberland"
GRAPHS_DIR = OUT_DIR / "graphs"
ANALYSIS_DIR = OUT_DIR / "analysis"

CACHE_DIR = ROOT / "data" / "cache"
TDOT_CACHE_DIR = CACHE_DIR / "tdot_traffic"

PRISEC_URL = "https://www2.census.gov/geo/tiger/TIGER2024/PRISECROADS/tl_2024_47_prisecroads.zip"
RAILS_URL = "https://www2.census.gov/geo/tiger/TIGER2024/RAILS/tl_2024_us_rails.zip"
POINTLM_URL = "https://www2.census.gov/geo/tiger/TIGER2024/POINTLM/tl_2024_47_pointlm.zip"
PLACE_URL = "https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_47_place.zip"
COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip"

TDOT_TRAFFIC_URL = (
    "https://services2.arcgis.com/nf3p7v7Zy4fTOh6M/arcgis/rest/services/"
    "Traffic_Lines/FeatureServer/0/query"
)
TDOT_FIELDS = (
    "ROUTE_ID,COUNTY_NUMBER,AADT,AADTYEAR,FUNCTIONAL_CLASS,IS_STATE_OWNED,"
    "MILEAGE,VMT,VHCL_SU_TRK,VHCL_MU_TRK"
)
TDOT_PAGE_SIZE = 2000

STATE_FIPS = "47"
CRS_FT = 2274  # NAD83 / Tennessee (ftUS)
HOME_COUNTY_FIPS = "141"  # Putnam

# Cities to label (TIGER PLACE names). County seats + Putnam's incorporated towns.
LABEL_PLACES = {
    "Cookeville", "Algood", "Baxter", "Monterey",  # Putnam
    "Sparta", "Livingston", "Crossville", "McMinnville", "Smithville",
    "Carthage", "Gainesboro", "Celina", "Byrdstown", "Jamestown",
    "Woodbury", "Spencer", "Lafayette",
}

# FHWA functional classification (TDOT FUNCTIONAL_CLASS codes)
FUNCTIONAL_CLASSES = {
    1: ("Interstate", "#b30000", 3.0),
    2: ("Freeway / Expressway", "#7a0177", 2.4),
    3: ("Other Principal Arterial", "#e6550d", 2.0),
    4: ("Minor Arterial", "#2b8cbe", 1.5),
    5: ("Major Collector", "#31a354", 1.0),
    6: ("Minor Collector", "#969696", 0.7),
    7: ("Local", "#d9d9d9", 0.35),
}

# AADT bins: (upper bound, label, color, linewidth)
AADT_BINS = [
    (1_000, "< 1,000", "#bdbdbd", 0.5),
    (5_000, "1,000 - 5,000", "#fed976", 1.0),
    (10_000, "5,000 - 10,000", "#feb24c", 1.6),
    (25_000, "10,000 - 25,000", "#fd8d3c", 2.4),
    (50_000, "25,000 - 50,000", "#f03b20", 3.4),
    (float("inf"), "50,000+", "#bd0026", 4.4),
]

BG = "white"
ACCENT = "#1a1a2e"
COUNTY_LINE = "#0f172a"
_HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
_HALO_THIN = [pe.withStroke(linewidth=2.0, foreground="white")]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_counties() -> List[Dict[str, str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    counties = manifest["counties"]
    for c in counties:
        c["county_short"] = c["county_name"].split(" County")[0].strip()
    return counties


def load_region_boundary(counties: List[Dict[str, str]], allow_downloads: bool):
    """County polygons for the region, EPSG:2274, with county_short labels."""
    gpd = require_geopandas()
    zip_path = download_cached(
        url=COUNTY_URL,
        cache_path=CACHE_DIR / "cb_2023_us_county_500k.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}")
    fips_set = {c["county_fips"].zfill(3) for c in counties}
    gdf = gdf.loc[
        (gdf["STATEFP"] == STATE_FIPS)
        & gdf["COUNTYFP"].astype(str).str.zfill(3).isin(fips_set)
    ].copy()
    gdf["county_fips"] = gdf["COUNTYFP"].astype(str).str.zfill(3)
    gdf["county_short"] = gdf["NAME"]
    return gdf[["county_fips", "county_short", "geometry"]].to_crs(epsg=CRS_FT)


def _clip_to_region(gdf, region):
    gpd = require_geopandas()
    gdf = gdf.to_crs(epsg=CRS_FT)
    return gpd.clip(gdf, region.union_all())


def load_prisec_roads(region, allow_downloads: bool):
    """Primary/secondary roads (interstates, US hwys, state routes), clipped."""
    gpd = require_geopandas()
    zip_path = download_cached(
        url=PRISEC_URL,
        cache_path=CACHE_DIR / "tl_2024_47_prisecroads.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}")
    return _clip_to_region(gdf[["FULLNAME", "RTTYP", "MTFCC", "geometry"]], region)


def load_rails(region, allow_downloads: bool):
    gpd = require_geopandas()
    zip_path = download_cached(
        url=RAILS_URL,
        cache_path=CACHE_DIR / "tl_2024_us_rails.zip",
        allow_downloads=allow_downloads,
        timeout=300,
    )
    gdf = gpd.read_file(f"zip://{zip_path}", bbox=tuple(region.to_crs(epsg=4326).total_bounds))
    return _clip_to_region(gdf[["FULLNAME", "geometry"]], region)


def load_airports(region, allow_downloads: bool):
    """Airport/airfield point landmarks (MTFCC K2451), clipped to the region."""
    gpd = require_geopandas()
    zip_path = download_cached(
        url=POINTLM_URL,
        cache_path=CACHE_DIR / "tl_2024_47_pointlm.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}")
    gdf = gdf.loc[gdf["MTFCC"] == "K2451"].copy()
    return _clip_to_region(gdf[["FULLNAME", "geometry"]], region)


def load_places(region, allow_downloads: bool):
    """Label points for the selected cities/towns, EPSG:2274."""
    gpd = require_geopandas()
    zip_path = download_cached(
        url=PLACE_URL,
        cache_path=CACHE_DIR / "tl_2024_47_place.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}")
    gdf = gdf.loc[gdf["NAME"].isin(LABEL_PLACES)].copy()
    gdf = gdf.to_crs(epsg=CRS_FT)
    gdf = gdf.loc[gdf.intersects(region.union_all())].copy()
    gdf["geometry"] = gdf.geometry.representative_point()
    return gdf[["NAME", "geometry"]]


def fetch_tdot_traffic(region, allow_downloads: bool):
    """TDOT Traffic Lines (segment AADT) for the region, EPSG:2274.

    The layer's COUNTY_NUMBER attribute is unreliable (local-road segments are
    frequently tagged with the wrong county), so we query by spatial envelope,
    clip to the region's county polygons, and assign each segment to a county
    by its midpoint. The raw envelope GeoJSON is cached so reruns are offline.
    """
    gpd = require_geopandas()
    TDOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = TDOT_CACHE_DIR / "tdot_traffic_lines_region.geojson"
    if not cache_path.exists():
        if not allow_downloads:
            raise FileNotFoundError(
                f"TDOT traffic cache missing and downloads disabled: {cache_path}"
            )
        minx, miny, maxx, maxy = region.to_crs(epsg=4326).total_bounds
        envelope = json.dumps({
            "xmin": minx - 0.02, "ymin": miny - 0.02,
            "xmax": maxx + 0.02, "ymax": maxy + 0.02,
            "spatialReference": {"wkid": 4326},
        })
        features: list = []
        offset = 0
        while True:
            params = {
                "where": "1=1",
                "geometry": envelope,
                "geometryType": "esriGeometryEnvelope",
                "inSR": 4326,
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": TDOT_FIELDS,
                "outSR": 4326,
                "orderByFields": "OBJECTID",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": TDOT_PAGE_SIZE,
            }
            resp = requests.get(TDOT_TRAFFIC_URL, params=params, timeout=120)
            resp.raise_for_status()
            page = resp.json()
            if "error" in page:
                raise RuntimeError(f"TDOT envelope query failed: {page['error']}")
            got = page.get("features", [])
            features.extend(got)
            LOGGER.info("TDOT envelope page at offset %d: %d features", offset, len(got))
            if len(got) < TDOT_PAGE_SIZE:
                break
            offset += len(got)
        cache_path.write_text(
            json.dumps({"type": "FeatureCollection", "features": features}),
            encoding="utf-8",
        )
        LOGGER.info("TDOT traffic: %d segments downloaded for region envelope", len(features))

    gdf = gpd.read_file(cache_path).to_crs(epsg=CRS_FT)
    gdf = gpd.clip(gdf, region.union_all())
    gdf = gdf.loc[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()

    # County assignment by segment midpoint (COUNTY_NUMBER is untrustworthy).
    midpoints = gdf.geometry.interpolate(0.5, normalized=True)
    lookup = gpd.sjoin(
        gpd.GeoDataFrame(geometry=midpoints, crs=gdf.crs),
        region[["county_fips", "county_short", "geometry"]],
        how="left", predicate="within",
    )
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    gdf["county_fips"] = lookup["county_fips"]
    gdf["county_short"] = lookup["county_short"]
    gdf = gdf.loc[gdf["county_fips"].notna()].copy()

    gdf["AADT"] = pd.to_numeric(gdf["AADT"], errors="coerce")
    gdf["FUNCTIONAL_CLASS"] = pd.to_numeric(gdf["FUNCTIONAL_CLASS"], errors="coerce")
    gdf["route_label"] = gdf["ROUTE_ID"].map(decode_route_id)
    return gdf


def decode_route_id(route_id) -> str:
    """TDOT LRS route id -> human label. '71I004001...' -> 'I-40', '71S011101...' -> 'SR-111'."""
    if route_id is None or (isinstance(route_id, float) and pd.isna(route_id)):
        return "Unnamed segment"
    m = re.match(r"^\d{2}([IUS])(\d{4})", str(route_id))
    if not m:
        return "Local road"
    kind, num = m.group(1), int(m.group(2))
    prefix = {"I": "I", "U": "US", "S": "SR"}[kind]
    return f"{prefix}-{num}"


def _is_signed_route(label: str) -> bool:
    return bool(re.match(r"^(I|US|SR)-\d+$", str(label)))


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------
def _base_ax(region, title: str, subtitle: str, figsize=(18, 14)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    region.plot(ax=ax, facecolor="#f4f6f8", edgecolor="none")
    region.boundary.plot(ax=ax, color=COUNTY_LINE, linewidth=1.2, zorder=5)
    for _, crow in region.iterrows():
        rep = crow.geometry.representative_point()
        ax.text(rep.x, rep.y, crow["county_short"].upper(),
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="#94a3b8", alpha=0.85, path_effects=_HALO, zorder=6)
    ax.set_title(title, fontsize=20, fontweight="bold", loc="left", pad=16, color=ACCENT)
    ax.text(0.0, 1.012, subtitle, transform=ax.transAxes,
            fontsize=10.5, color="#64748b", style="italic")
    ax.set_axis_off()
    ax.set_aspect("equal")
    return fig, ax


def _draw_places(ax, places, fontsize=9.5):
    for _, prow in places.iterrows():
        ax.scatter(prow.geometry.x, prow.geometry.y, s=16, color="#111827", zorder=8)
        ax.annotate(prow["NAME"], (prow.geometry.x, prow.geometry.y),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=fontsize, fontweight="bold", color="#111827",
                    path_effects=_HALO_THIN, zorder=8)


def _save(fig, stem: Path) -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
        LOGGER.info("Saved %s", out)
    plt.close(fig)


def _shorten_route_name(name: str) -> str:
    name = str(name or "").strip()
    name = re.sub(r"^I-?\s*", "I-", name)
    name = re.sub(r"^US Hwy\s*", "US-", name)
    name = re.sub(r"^State (?:Rte|Hwy)\s*", "SR-", name)
    return name


def _label_routes(ax, roads, min_len_ft: float, color: str, fontsize: float, max_labels: int):
    """Label each named route once, at the midpoint of its longest piece."""
    named = roads.loc[roads["FULLNAME"].notna() & roads["FULLNAME"].str.strip().ne("")]
    if named.empty:
        return
    lengths = named.geometry.length.groupby(named["FULLNAME"]).sum().sort_values(ascending=False)
    labeled = 0
    seen: set = set()
    for name, total_len in lengths.items():
        if total_len < min_len_ft or labeled >= max_labels:
            break
        # One label per route: "I- 40" and "I- 40 E" are the same road.
        key = re.sub(r"\s+[NSEW]$", "", _shorten_route_name(name))
        if key in seen:
            continue
        seen.add(key)
        parts = named.loc[named["FULLNAME"] == name].geometry.explode(ignore_index=True)
        longest = parts.iloc[parts.length.argmax()]
        pt = longest.interpolate(0.5, normalized=True)
        ax.text(pt.x, pt.y, _shorten_route_name(name),
                ha="center", va="center", fontsize=fontsize, fontweight="bold",
                color=color, path_effects=_HALO, zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor=color, linewidth=0.9, alpha=0.92))
        labeled += 1


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
def render_highway_map(region, roads, places) -> None:
    fig, ax = _base_ax(
        region,
        "Upper Cumberland Region — Highway Network",
        "Interstates, US highways, and Tennessee state routes "
        "(Census TIGER/Line 2024 primary & secondary roads).",
    )

    styles = [
        ("S", "#3182bd", 1.3, "State route", 3),
        ("U", "#e6550d", 2.2, "US highway", 4),
        ("I", "#b30000", 3.2, "Interstate", 5),
    ]
    other = roads.loc[~roads["RTTYP"].isin({s[0] for s in styles})]
    if not other.empty:
        other.plot(ax=ax, color="#c2c8d0", linewidth=0.7, zorder=2)
    for rttyp, color, lw, _, z in styles:
        sel = roads.loc[roads["RTTYP"] == rttyp]
        if not sel.empty:
            sel.plot(ax=ax, color=color, linewidth=lw, zorder=z)

    _label_routes(ax, roads.loc[roads["RTTYP"] == "I"], 5_000, "#b30000", 11, 3)
    _label_routes(ax, roads.loc[roads["RTTYP"] == "U"], 40_000, "#e6550d", 9.5, 6)
    _label_routes(ax, roads.loc[roads["RTTYP"] == "S"], 120_000, "#3182bd", 8.5, 14)
    _draw_places(ax, places)

    handles = [Line2D([0], [0], color=c, lw=lw, label=lbl) for _, c, lw, lbl, _ in reversed(styles)]
    handles.append(Line2D([0], [0], color="#c2c8d0", lw=0.9, label="Other primary/secondary road"))
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=True, framealpha=0.95)
    _save(fig, GRAPHS_DIR / "uc_highway_network")


def render_functional_class_map(region, traffic, places) -> None:
    fig, ax = _base_ax(
        region,
        "Upper Cumberland Region — Road Functional Classification",
        "FHWA functional classes from TDOT Traffic Lines (local roads shown faintly for context).",
    )
    # Draw local -> interstate so major routes sit on top.
    for fc in sorted(FUNCTIONAL_CLASSES, reverse=True):
        label, color, lw = FUNCTIONAL_CLASSES[fc]
        sel = traffic.loc[traffic["FUNCTIONAL_CLASS"] == fc]
        if not sel.empty:
            sel.plot(ax=ax, color=color, linewidth=lw, zorder=2 + (8 - fc))
    _draw_places(ax, places)
    handles = [
        Line2D([0], [0], color=color, lw=max(lw, 1.0), label=f"{fc} — {label}")
        for fc, (label, color, lw) in FUNCTIONAL_CLASSES.items()
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=True,
              framealpha=0.95, title="FHWA functional class")
    _save(fig, GRAPHS_DIR / "uc_functional_class")


def render_rail_airport_map(region, roads, rails, airports, places) -> None:
    fig, ax = _base_ax(
        region,
        "Upper Cumberland Region — Railways & Airports",
        "Rail lines (TIGER 2024) and airports/airfields (TIGER point landmarks) over the highway network.",
    )
    major = roads.loc[roads["RTTYP"].isin(["I", "U", "S"])]
    major.plot(ax=ax, color="#c2c8d0", linewidth=0.9, zorder=2)
    if not rails.empty:
        rails.plot(ax=ax, color="#4a2c0a", linewidth=1.8, zorder=4)
        rails.plot(ax=ax, color="white", linewidth=0.6, linestyle=(0, (1, 3)), zorder=5)
        # Label distinct rail owners/lines once each.
        _label_rails(ax, rails)
    if not airports.empty:
        ax.scatter(airports.geometry.x, airports.geometry.y, marker="^", s=140,
                   color="#1d4ed8", edgecolor="white", linewidth=1.2, zorder=7)
        for _, arow in airports.iterrows():
            ax.annotate(str(arow["FULLNAME"]), (arow.geometry.x, arow.geometry.y),
                        xytext=(8, -12), textcoords="offset points",
                        fontsize=8.8, fontweight="bold", color="#1d4ed8",
                        path_effects=_HALO_THIN, zorder=7)
    _draw_places(ax, places)
    handles = [
        Line2D([0], [0], color="#4a2c0a", lw=2.0, label="Railway"),
        Line2D([0], [0], color="#c2c8d0", lw=1.0, label="Highway network"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#1d4ed8",
               markeredgecolor="white", markersize=11, label="Airport / airfield"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=True, framealpha=0.95)
    _save(fig, GRAPHS_DIR / "uc_rail_airports")


def _label_rails(ax, rails) -> None:
    named = rails.loc[rails["FULLNAME"].notna() & rails["FULLNAME"].str.strip().ne("")]
    for name, grp in named.groupby("FULLNAME"):
        parts = grp.geometry.explode(ignore_index=True)
        longest = parts.iloc[parts.length.argmax()]
        if longest.length < 30_000:
            continue
        pt = longest.interpolate(0.5, normalized=True)
        ax.text(pt.x, pt.y, str(name), ha="center", va="bottom", fontsize=8.2,
                style="italic", color="#4a2c0a", path_effects=_HALO_THIN, zorder=6)


def _aadt_bin_index(aadt: float) -> int:
    for i, (upper, _, _, _) in enumerate(AADT_BINS):
        if aadt < upper:
            return i
    return len(AADT_BINS) - 1


def _plot_aadt(ax, traffic) -> None:
    valid = traffic.loc[traffic["AADT"].fillna(0) > 0].copy()
    valid["aadt_bin"] = valid["AADT"].map(_aadt_bin_index)
    for i, (_, _, color, lw) in enumerate(AADT_BINS):
        sel = valid.loc[valid["aadt_bin"] == i]
        if not sel.empty:
            sel.plot(ax=ax, color=color, linewidth=lw, zorder=2 + i)


def _aadt_legend(ax, year: str) -> None:
    handles = [
        Line2D([0], [0], color=color, lw=max(lw, 1.0), label=label)
        for _, label, color, lw in AADT_BINS
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=True,
              framealpha=0.95, title=f"AADT (vehicles/day, {year})")


def render_aadt_map(region, traffic, places) -> None:
    year = _dominant_year(traffic)
    fig, ax = _base_ax(
        region,
        "Upper Cumberland Region — Average Daily Traffic",
        f"TDOT segment-level Annual Average Daily Traffic ({year}). "
        "Line color and weight scale with traffic volume.",
    )
    _plot_aadt(ax, traffic)
    _draw_places(ax, places)
    _aadt_legend(ax, year)

    # Busiest-segment leaderboard (signed routes only, one entry per route per county).
    top = (
        traffic.loc[(traffic["AADT"].fillna(0) > 0) & traffic["route_label"].map(_is_signed_route)]
        .sort_values("AADT", ascending=False)
        .drop_duplicates(subset=["county_short", "route_label"])
        .head(8)
    )
    lines = ["BUSIEST SEGMENTS (region-wide)", "─" * 38]
    for _, r in top.iterrows():
        lines.append(f"{r['route_label']:<8} {r['county_short']:<11} {int(r['AADT']):>7,} veh/day")
    ax.annotate("\n".join(lines), xy=(0.005, 0.005), xycoords="axes fraction",
                fontsize=9, fontfamily="monospace", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc",
                          edgecolor="#94a3b8", alpha=0.96), zorder=10)
    _save(fig, GRAPHS_DIR / "uc_aadt")


def render_putnam_aadt_map(region, traffic, places) -> None:
    putnam = region.loc[region["county_fips"] == HOME_COUNTY_FIPS]
    ptraffic = traffic.loc[traffic["county_fips"] == HOME_COUNTY_FIPS]
    year = _dominant_year(ptraffic)
    fig, ax = _base_ax(
        putnam,
        "Putnam County — Average Daily Traffic",
        f"TDOT segment-level Annual Average Daily Traffic ({year}).",
        figsize=(16, 12),
    )
    _plot_aadt(ax, ptraffic)
    _draw_places(ax, places.loc[places.intersects(putnam.union_all().buffer(1000))], fontsize=11)
    _aadt_legend(ax, year)

    # Annotate the busiest segment on each of the top signed routes; cycle the
    # offsets so the Cookeville cluster stays legible.
    top = (
        ptraffic.loc[(ptraffic["AADT"].fillna(0) > 0) & ptraffic["route_label"].map(_is_signed_route)]
        .sort_values("AADT", ascending=False)
        .drop_duplicates(subset=["route_label"])
        .head(6)
    )
    offsets = [(14, 14), (16, -26), (-95, 20), (18, 34), (-105, -30), (22, -44)]
    for i, (_, r) in enumerate(top.iterrows()):
        pt = r.geometry.interpolate(0.5, normalized=True)
        ax.annotate(f"{r['route_label']}: {int(r['AADT']):,}",
                    (pt.x, pt.y), xytext=offsets[i % len(offsets)],
                    textcoords="offset points",
                    fontsize=9.5, fontweight="bold", color="#7f1d1d",
                    path_effects=_HALO_THIN, zorder=9,
                    arrowprops=dict(arrowstyle="-", color="#7f1d1d", lw=0.8))

    # Full leaderboard box, including high-volume local segments (identified only).
    ptop = (
        ptraffic.loc[(ptraffic["AADT"].fillna(0) > 0) & ptraffic["ROUTE_ID"].notna()]
        .sort_values("AADT", ascending=False)
        .drop_duplicates(subset=["route_label"])
        .head(10)
    )
    lines = [f"BUSIEST PUTNAM SEGMENTS ({year})", "─" * 34]
    for _, r in ptop.iterrows():
        lines.append(f"{r['route_label']:<16} {int(r['AADT']):>7,} veh/day")
    ax.annotate("\n".join(lines), xy=(0.005, 0.005), xycoords="axes fraction",
                fontsize=9, fontfamily="monospace", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc",
                          edgecolor="#94a3b8", alpha=0.96), zorder=10)
    _save(fig, GRAPHS_DIR / "putnam_aadt")


def _dominant_year(traffic) -> str:
    years = traffic["AADTYEAR"].dropna().astype(str)
    return years.mode().iloc[0] if not years.empty else "latest"


# ---------------------------------------------------------------------------
# CSV outputs
# ---------------------------------------------------------------------------
def write_csvs(traffic) -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(traffic.drop(columns="geometry"))
    df["MILEAGE"] = pd.to_numeric(df["MILEAGE"], errors="coerce")
    df["VMT"] = pd.to_numeric(df["VMT"], errors="coerce")

    # One row per signed route per county; distinct local roads kept by ROUTE_ID.
    # Segments with no ROUTE_ID at all are excluded (unidentifiable).
    valid = df.loc[(df["AADT"].fillna(0) > 0) & df["ROUTE_ID"].notna()].copy()
    valid["dedupe_key"] = np.where(
        valid["route_label"].map(_is_signed_route),
        valid["county_short"] + "|" + valid["route_label"],
        valid["county_short"] + "|" + valid["ROUTE_ID"].astype(str),
    )
    top = (
        valid.sort_values("AADT", ascending=False)
        .drop_duplicates(subset=["dedupe_key"])
        .head(40)
        .loc[:, ["county_short", "route_label", "ROUTE_ID", "AADT", "AADTYEAR",
                 "FUNCTIONAL_CLASS", "MILEAGE", "VMT", "VHCL_SU_TRK", "VHCL_MU_TRK"]]
        .rename(columns={
            "county_short": "county", "AADTYEAR": "aadt_year",
            "FUNCTIONAL_CLASS": "functional_class", "MILEAGE": "segment_miles",
            "VMT": "vmt", "VHCL_SU_TRK": "single_unit_truck_pct",
            "VHCL_MU_TRK": "multi_unit_truck_pct",
        })
    )
    top.insert(0, "rank", range(1, len(top) + 1))
    top_out = ANALYSIS_DIR / "uc_top_aadt_segments.csv"
    top.to_csv(top_out, index=False)
    LOGGER.info("Top segments CSV -> %s", top_out)

    rows = []
    for county, grp in df.groupby("county_short"):
        gvalid = grp.loc[(grp["AADT"].fillna(0) > 0) & grp["ROUTE_ID"].notna()]
        busiest = gvalid.loc[gvalid["AADT"].idxmax()] if not gvalid.empty else None
        rows.append({
            "county": county,
            "segments": len(grp),
            "road_miles": round(grp["MILEAGE"].sum(), 1),
            "interstate_miles": round(grp.loc[grp["FUNCTIONAL_CLASS"] == 1, "MILEAGE"].sum(), 1),
            "arterial_miles": round(grp.loc[grp["FUNCTIONAL_CLASS"].isin([2, 3, 4]), "MILEAGE"].sum(), 1),
            "daily_vmt": round(grp["VMT"].sum(), 0),
            "max_aadt": int(busiest["AADT"]) if busiest is not None else pd.NA,
            "max_aadt_route": busiest["route_label"] if busiest is not None else "",
        })
    summary = pd.DataFrame(rows).sort_values("daily_vmt", ascending=False)
    summary_out = ANALYSIS_DIR / "uc_county_traffic_summary.csv"
    summary.to_csv(summary_out, index=False)
    LOGGER.info("County summary CSV -> %s", summary_out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-downloads", action="store_true",
                        help="Disallow network fetches (requires fully populated caches).")
    args = parser.parse_args()
    allow = not args.no_downloads

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    counties = load_counties()
    region = load_region_boundary(counties, allow)
    LOGGER.info("Region boundary: %d counties.", len(region))

    roads = load_prisec_roads(region, allow)
    LOGGER.info("Primary/secondary roads: %d features.", len(roads))
    rails = load_rails(region, allow)
    LOGGER.info("Rail lines: %d features.", len(rails))
    airports = load_airports(region, allow)
    LOGGER.info("Airports/airfields: %d points.", len(airports))
    places = load_places(region, allow)
    LOGGER.info("Place labels: %d.", len(places))
    traffic = fetch_tdot_traffic(region, allow)
    LOGGER.info("TDOT traffic segments: %d (AADT year mode: %s).",
                len(traffic), _dominant_year(traffic))

    render_highway_map(region, roads, places)
    render_functional_class_map(region, traffic, places)
    render_rail_airport_map(region, roads, rails, airports, places)
    render_aadt_map(region, traffic, places)
    render_putnam_aadt_map(region, traffic, places)
    write_csvs(traffic)

    print("\n=== Upper Cumberland transportation maps complete ===")
    print(f"  graphs   -> {GRAPHS_DIR}")
    print(f"  analysis -> {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
