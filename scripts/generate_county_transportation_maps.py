"""
Summary:
- County-level transportation deep dives for a given set of counties (default:
  Cannon and Cumberland), each with two maps and two data-breakdown CSVs.

Reuses the region-wide loaders and render helpers from
generate_uc_transportation_maps.py. All inputs are already cached from the
region-wide run (TIGER roads/rails/airports/places, cb_2023 county polygons,
TDOT traffic envelope) so this script runs offline by default.

Outputs (under data-output/analytics/transportation/upper_cumberland/):
  graphs/<slug>_aadt.{svg,png}              - county AADT zoom (traffic)
  graphs/<slug>_transportation.{svg,png}    - highway/rail/airport network + municipalities
  analysis/<slug>_top_segments.csv          - busiest named-route segments in the county
  analysis/<slug>_municipality_traffic.csv  - each municipality + nearest named route/AADT
  analysis/<slug>_county_traffic_stats.json - road-miles-by-class, VMT, truck share summary
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import generate_uc_transportation_maps as base  # noqa: E402
from apps.analytics.geo import require_geopandas  # noqa: E402

LOGGER = logging.getLogger(__name__)

GRAPHS_DIR = base.GRAPHS_DIR
ANALYSIS_DIR = base.ANALYSIS_DIR
CRS_FT = base.CRS_FT

# LSAD codes: 25 = city, 43 = town (both incorporated), 57 = CDP (unincorporated)
PLACE_KIND = {"25": "City", "43": "Town", "57": "CDP (unincorporated)"}

TARGET_COUNTIES = {
    "cannon": "015",
    "cumberland": "035",
}


def load_places_in_county(county_row, allow_downloads: bool):
    """All TIGER PLACE features (incorporated + CDP) inside one county polygon."""
    gpd = require_geopandas()
    zip_path = base.download_cached(
        url=base.PLACE_URL,
        cache_path=base.CACHE_DIR / "tl_2024_47_place.zip",
        allow_downloads=allow_downloads,
    )
    gdf = gpd.read_file(f"zip://{zip_path}").to_crs(epsg=CRS_FT)
    gdf = gdf.loc[gdf.intersects(county_row.geometry)].copy()
    gdf["place_kind"] = gdf["LSAD"].map(PLACE_KIND).fillna("Place")
    gdf["label_point"] = gdf.geometry.representative_point()
    return gdf[["NAME", "place_kind", "ALAND", "geometry", "label_point"]]


def render_county_aadt_map(county_row, traffic, places) -> str:
    slug = TARGET_COUNTIES_REV[county_row["county_fips"]]
    ctraffic = traffic.loc[traffic["county_fips"] == county_row["county_fips"]]
    year = base._dominant_year(ctraffic)
    gpd = require_geopandas()
    single_county = gpd.GeoDataFrame([county_row], crs=traffic.crs)

    fig, ax = base._base_ax(
        single_county,
        f"{county_row['county_short']} County — Average Daily Traffic",
        f"TDOT segment-level Annual Average Daily Traffic ({year}). "
        "Line color and weight scale with traffic volume.",
        figsize=(15, 12),
    )
    base._plot_aadt(ax, ctraffic)

    place_pts = gpd.GeoDataFrame(places.drop(columns="geometry").assign(geometry=places["label_point"]),
                                  crs=places.crs, geometry="geometry")
    for _, prow in place_pts.iterrows():
        ax.scatter(prow.geometry.x, prow.geometry.y, s=16, color="#111827", zorder=8)
        ax.annotate(prow["NAME"], (prow.geometry.x, prow.geometry.y),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=9.5, fontweight="bold", color="#111827",
                    path_effects=base._HALO_THIN, zorder=8)
    base._aadt_legend(ax, year)

    top = (
        ctraffic.loc[(ctraffic["AADT"].fillna(0) > 0) & ctraffic["ROUTE_ID"].notna()]
        .sort_values("AADT", ascending=False)
        .drop_duplicates(subset=["route_label"])
        .head(10)
    )
    lines = [f"BUSIEST {county_row['county_short'].upper()} SEGMENTS ({year})", "─" * 40]
    for _, r in top.iterrows():
        lines.append(f"{r['route_label']:<16} {int(r['AADT']):>7,} veh/day")
    ax.annotate("\n".join(lines), xy=(0.005, 0.005), xycoords="axes fraction",
                fontsize=9, fontfamily="monospace", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc",
                          edgecolor="#94a3b8", alpha=0.96), zorder=10)

    stem = GRAPHS_DIR / f"{slug}_aadt"
    base._save(fig, stem)
    return slug


def render_county_transportation_map(county_row, roads, rails, airports, places) -> None:
    gpd = require_geopandas()
    single_county = gpd.GeoDataFrame([county_row], crs=roads.crs)
    slug = TARGET_COUNTIES_REV[county_row["county_fips"]]

    fig, ax = base._base_ax(
        single_county,
        f"{county_row['county_short']} County — Transportation Network",
        "Highway network (TIGER 2024), rail, airports, and incorporated "
        "places / census-designated places.",
        figsize=(15, 12),
    )

    styles = [
        ("S", "#3182bd", 1.6, "State route", 3),
        ("U", "#e6550d", 2.6, "US highway", 4),
        ("I", "#b30000", 3.6, "Interstate", 5),
    ]
    other = roads.loc[~roads["RTTYP"].isin({s[0] for s in styles})]
    if not other.empty:
        other.plot(ax=ax, color="#c2c8d0", linewidth=0.8, zorder=2)
    for rttyp, color, lw, _, z in styles:
        sel = roads.loc[roads["RTTYP"] == rttyp]
        if not sel.empty:
            sel.plot(ax=ax, color=color, linewidth=lw, zorder=z)

    base._label_routes(ax, roads.loc[roads["RTTYP"] == "I"], 3_000, "#b30000", 11, 3)
    base._label_routes(ax, roads.loc[roads["RTTYP"] == "U"], 10_000, "#e6550d", 10, 6)
    base._label_routes(ax, roads.loc[roads["RTTYP"] == "S"], 15_000, "#3182bd", 9, 14)

    if not rails.empty:
        rails.plot(ax=ax, color="#4a2c0a", linewidth=2.0, zorder=4)
        rails.plot(ax=ax, color="white", linewidth=0.7, linestyle=(0, (1, 3)), zorder=5)
        base._label_rails(ax, rails)

    if not airports.empty:
        ax.scatter(airports.geometry.x, airports.geometry.y, marker="^", s=160,
                   color="#1d4ed8", edgecolor="white", linewidth=1.2, zorder=7)
        for _, arow in airports.iterrows():
            ax.annotate(str(arow["FULLNAME"]), (arow.geometry.x, arow.geometry.y),
                        xytext=(8, -12), textcoords="offset points",
                        fontsize=9, fontweight="bold", color="#1d4ed8",
                        path_effects=base._HALO_THIN, zorder=7)

    for _, prow in places.iterrows():
        pt = prow["label_point"]
        marker = "s" if prow["place_kind"] != "CDP (unincorporated)" else "o"
        ax.scatter(pt.x, pt.y, s=34, marker=marker, color="#111827",
                   edgecolor="white", linewidth=0.8, zorder=8)
        ax.annotate(f"{prow['NAME']}", (pt.x, pt.y),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=9.8, fontweight="bold", color="#111827",
                    path_effects=base._HALO_THIN, zorder=8)

    handles = [Line2D([0], [0], color=c, lw=lw, label=lbl) for _, c, lw, lbl, _ in reversed(styles)]
    handles.append(Line2D([0], [0], color="#c2c8d0", lw=0.9, label="Other primary/secondary road"))
    handles.append(Line2D([0], [0], color="#4a2c0a", lw=2.0, label="Railway"))
    handles.append(Line2D([0], [0], marker="^", color="none", markerfacecolor="#1d4ed8",
                           markeredgecolor="white", markersize=11, label="Airport / airfield"))
    handles.append(Line2D([0], [0], marker="s", color="none", markerfacecolor="#111827",
                           markeredgecolor="white", markersize=9, label="Incorporated city/town"))
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#111827",
                           markeredgecolor="white", markersize=9, label="Census-designated place"))
    ax.legend(handles=handles, loc="upper right", fontsize=9.5, frameon=True, framealpha=0.95)

    base._save(fig, GRAPHS_DIR / f"{slug}_transportation")


def write_county_breakdown(county_row, traffic, places) -> None:
    slug = TARGET_COUNTIES_REV[county_row["county_fips"]]
    ctraffic = pd.DataFrame(traffic.loc[traffic["county_fips"] == county_row["county_fips"]].drop(columns="geometry"))
    ctraffic["MILEAGE"] = pd.to_numeric(ctraffic["MILEAGE"], errors="coerce")
    ctraffic["VMT"] = pd.to_numeric(ctraffic["VMT"], errors="coerce")

    valid = ctraffic.loc[(ctraffic["AADT"].fillna(0) > 0) & ctraffic["ROUTE_ID"].notna()].copy()
    valid = valid.sort_values("AADT", ascending=False).drop_duplicates(subset=["route_label"])
    top = valid.head(20)[
        ["route_label", "ROUTE_ID", "AADT", "AADTYEAR", "FUNCTIONAL_CLASS",
         "MILEAGE", "VMT", "VHCL_SU_TRK", "VHCL_MU_TRK"]
    ].rename(columns={
        "AADTYEAR": "aadt_year", "FUNCTIONAL_CLASS": "functional_class",
        "MILEAGE": "segment_miles", "VMT": "vmt",
        "VHCL_SU_TRK": "single_unit_truck_pct", "VHCL_MU_TRK": "multi_unit_truck_pct",
    })
    top.insert(0, "rank", range(1, len(top) + 1))
    top_out = ANALYSIS_DIR / f"{slug}_top_segments.csv"
    top.to_csv(top_out, index=False)
    LOGGER.info("Top segments CSV -> %s", top_out)

    # Nearest named-route AADT context per municipality.
    gpd = require_geopandas()
    signed = traffic.loc[
        (traffic["county_fips"] == county_row["county_fips"])
        & (traffic["AADT"].fillna(0) > 0)
        & traffic["route_label"].map(base._is_signed_route)
    ].copy()
    # Within a 1.5 mi radius, report the highest-AADT segment rather than the
    # pure-nearest one: TDOT tags short interstate ramp/connector fragments
    # with the same route_id as the mainline, and those ramps carry a small
    # fraction of mainline AADT, so "nearest point" can pick a ramp instead of
    # the road that actually defines the municipality's traffic exposure.
    RADIUS_FT = 1.5 * 5280
    rows = []
    for _, prow in places.iterrows():
        pt = prow["label_point"]
        if signed.empty:
            rows.append({"municipality": prow["NAME"], "place_kind": prow["place_kind"],
                         "nearest_route": None, "nearest_route_aadt": None, "distance_miles": None})
            continue
        dists = signed.geometry.distance(pt)
        nearby = dists.loc[dists <= RADIUS_FT]
        if nearby.empty:
            idx = dists.idxmin()
        else:
            idx = signed.loc[nearby.index, "AADT"].idxmax()
        best = signed.loc[idx]
        rows.append({
            "municipality": prow["NAME"],
            "place_kind": prow["place_kind"],
            "nearest_route": best["route_label"],
            "nearest_route_aadt": int(best["AADT"]),
            "distance_miles": round(dists.loc[idx] / 5280.0, 2),
        })
    muni_df = pd.DataFrame(rows).sort_values("nearest_route_aadt", ascending=False)
    muni_out = ANALYSIS_DIR / f"{slug}_municipality_traffic.csv"
    muni_df.to_csv(muni_out, index=False)
    LOGGER.info("Municipality traffic CSV -> %s", muni_out)

    stats = {
        "county": county_row["county_short"],
        "aadt_year_mode": base._dominant_year(ctraffic),
        "segments": int(len(ctraffic)),
        "road_miles_total": round(float(ctraffic["MILEAGE"].sum()), 1),
        "interstate_miles": round(float(ctraffic.loc[ctraffic["FUNCTIONAL_CLASS"] == 1, "MILEAGE"].sum()), 1),
        "arterial_miles": round(float(ctraffic.loc[ctraffic["FUNCTIONAL_CLASS"].isin([2, 3, 4]), "MILEAGE"].sum()), 1),
        "collector_miles": round(float(ctraffic.loc[ctraffic["FUNCTIONAL_CLASS"].isin([5, 6]), "MILEAGE"].sum()), 1),
        "local_miles": round(float(ctraffic.loc[ctraffic["FUNCTIONAL_CLASS"] == 7, "MILEAGE"].sum()), 1),
        "daily_vmt": round(float(ctraffic["VMT"].sum()), 0),
        "max_aadt": int(top.iloc[0]["AADT"]) if not top.empty else None,
        "max_aadt_route": top.iloc[0]["route_label"] if not top.empty else None,
        "municipalities": muni_df["municipality"].tolist(),
    }
    stats_out = ANALYSIS_DIR / f"{slug}_county_traffic_stats.json"
    stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    LOGGER.info("County stats JSON -> %s", stats_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counties", nargs="+", default=list(TARGET_COUNTIES),
                        help="County slugs to render (default: cannon cumberland).")
    parser.add_argument("--no-downloads", action="store_true",
                        help="Disallow network fetches (requires fully populated caches).")
    args = parser.parse_args()
    allow = not args.no_downloads

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    global TARGET_COUNTIES_REV
    TARGET_COUNTIES_REV = {v: k for k, v in TARGET_COUNTIES.items()}

    counties = base.load_counties()
    region = base.load_region_boundary(counties, allow)
    roads_full = base.load_prisec_roads(region, allow)
    rails_full = base.load_rails(region, allow)
    airports_full = base.load_airports(region, allow)
    traffic = base.fetch_tdot_traffic(region, allow)

    for slug in args.counties:
        fips = TARGET_COUNTIES[slug]
        county_row = region.loc[region["county_fips"] == fips].iloc[0]
        LOGGER.info("Rendering %s County (FIPS %s)", county_row["county_short"], fips)

        gpd = require_geopandas()
        county_poly = county_row.geometry
        roads = roads_full.loc[roads_full.intersects(county_poly)].copy()
        rails = rails_full.loc[rails_full.intersects(county_poly)].copy()
        airports = airports_full.loc[airports_full.intersects(county_poly)].copy()
        places = load_places_in_county(county_row, allow)

        render_county_aadt_map(county_row, traffic, places)
        render_county_transportation_map(county_row, roads, rails, airports, places)
        write_county_breakdown(county_row, traffic, places)

    print("\n=== County transportation deep dives complete ===")
    print(f"  graphs   -> {GRAPHS_DIR}")
    print(f"  analysis -> {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
