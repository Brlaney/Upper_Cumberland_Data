# uc-data

Civic data analytics for the **Upper Cumberland region** of Tennessee — 14 counties
centered on Cookeville/Putnam County. Python pipelines that pull public data
(U.S. Census Bureau, Census TIGER/Line, TDOT) and render maps, charts, and
ranked CSVs.

All inputs are public datasets. All outputs are reproducible from scratch with
the commands below.

## Sample output

| | |
|---|---|
| ![Highway network](assets/uc_highway_network.png) | ![Average daily traffic](assets/uc_aadt.png) |
| Federal & state highway network | Average Daily Traffic (TDOT, 2024–2025) |
| ![Functional class](assets/uc_functional_class.png) | ![Rail and airports](assets/uc_rail_airports.png) |
| FHWA functional classification | Railways & airports |

## What's here

- **`apps/analytics/census/`** — Census Bureau pipeline: ACS, Decennial PL,
  and PEP extracts for each county and the region; per-county and regional
  charts (population/income trends, hardship, race/ethnicity composition),
  a tract-level economic stress index, choropleth map assets, and a static
  HTML dashboard.
- **`scripts/generate_uc_transportation_maps.py`** — transportation map
  suite: highway network, FHWA functional classification, railways +
  airports, and segment-level Average Daily Traffic (region-wide and a
  Putnam County zoom), plus ranked busiest-segment and per-county traffic
  CSVs.
- **`apps/analytics/geo.py`** — shared helpers (cached downloads, lazy
  geopandas import).
- **`data/json/upper_cumberland_counties.json`** — the 14-county region
  manifest (names, slugs, FIPS codes).
- **`docs/DATA_DICTIONARY.md`** — schemas for every generated dataset:
  columns, units, join keys, and methodology notes.

## Quickstart

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional but recommended: Census API key (free)
# https://api.census.gov/data/key_signup.html
copy .env.example .env.local   # then paste your key

# Transportation maps (downloads TIGER + TDOT data on first run, ~160 MB cached)
python scripts/generate_uc_transportation_maps.py

# Census pipeline for every county in the region
python -m apps.analytics.census.batch --output-dir data-output/analytics/census
```

Outputs land under `data-output/` (gitignored). Downloads are cached under
`data/cache/`, so reruns are offline-friendly (`--no-downloads` on the
transportation script enforces cache-only).

## Data sources

| Source | Used for |
|---|---|
| [Census ACS / Decennial / PEP APIs](https://www.census.gov/data/developers/data-sets.html) | Demographics, income, poverty, housing |
| [TIGER/Line 2024](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html) | Roads, rails, airports, places, tracts |
| [Census cartographic boundaries (cb_2023, 1:500k)](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html) | County outlines |
| [TDOT Traffic Lines (ArcGIS FeatureServer)](https://services2.arcgis.com/nf3p7v7Zy4fTOh6M/arcgis/rest/services/Traffic_Lines/FeatureServer/0) | AADT, functional class, truck shares, VMT |

A note on the TDOT layer: its `COUNTY_NUMBER` attribute is unreliable on many
local-road segments, so the transportation script ignores it — segments are
fetched by bounding box, clipped to county polygons, and assigned to counties
geometrically by segment midpoint.

## The region

Cannon, Clay, Cumberland, DeKalb, Fentress, Jackson, Macon, Overton, Pickett,
Putnam, Smith, Van Buren, Warren, and White counties.

Headline numbers from the traffic data (2024–2025 counts): I-40 through
Putnam County is the busiest road in the region at ~57,900 vehicles/day
(about a quarter of it multi-unit trucks), and Putnam leads the region in
daily vehicle-miles traveled at ~6.5M. Only three of the fourteen counties
have interstate mileage (Putnam, Cumberland, Smith).
