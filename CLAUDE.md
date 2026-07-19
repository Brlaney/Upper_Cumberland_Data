# CLAUDE.md

## Project overview

uc-data is a public civic-analytics repo for the 14-county Upper Cumberland
region of Tennessee. It renders maps, charts, and CSVs from public data only
(Census Bureau APIs, TIGER/Line, TDOT). It must never contain voter files,
campaign research, or any personally identifying data — public aggregate
datasets only.

## Tech stack

- **Python 3.12+**, pandas / numpy / scipy / seaborn
- **geopandas / shapely / pyproj** for geospatial work, **matplotlib** for rendering
- Census Bureau API (key in `.env.local` as `CENSUS_API_KEY`)
- **unittest** (not pytest) if tests are added

## Layout

```
apps/analytics/census/   # Census API pipeline, charts, stats, regional analysis
apps/analytics/geo.py    # Shared helpers: download_cached, require_geopandas
scripts/                 # Standalone map generators (transportation suite)
data/json/               # Tracked reference inputs (region manifest)
docs/                    # DATA_DICTIONARY.md — schemas for every generated dataset
data/cache/              # Downloaded TIGER/TDOT data (gitignored)
data-output/             # Generated artifacts (gitignored)
assets/                  # Tracked sample renders for the README
```

## Key commands

```bash
python scripts/generate_uc_transportation_maps.py            # full run
python scripts/generate_uc_transportation_maps.py --no-downloads  # cache-only
python -m apps.analytics.census.batch --output-dir data-output/analytics/census
```

## Conventions

- `from __future__ import annotations` in every module; type hints throughout.
- `pathlib.Path` everywhere; `mkdir(parents=True, exist_ok=True)` before writing.
- `pd.to_numeric(..., errors="coerce")` for numeric conversions.
- `logging.getLogger(__name__)` per module.
- Map CRS: EPSG:2274 (NAD83 / Tennessee ft-US) for rendering; EPSG:4326 for API queries.
- Downloads always go through `apps.analytics.geo.download_cached` so reruns hit cache.

## Geographic constants

- State FIPS `47` (Tennessee); region counties listed in
  `data/json/upper_cumberland_counties.json` (Putnam is `141`).

## Working with the data

Read `docs/DATA_DICTIONARY.md` before interpreting any generated CSV/JSON —
it documents every table's columns, units, join keys (`county_geoid`,
`tract_geoid`, slugs), and the stress-index methodology. The full ACS
extracts under `data-output/analytics/census/full/` are long-format and
self-describing (`variable_code` + `variable_label` per row).

## Data-quality notes

- TDOT Traffic Lines: `COUNTY_NUMBER` is wrong on many local-road segments —
  never filter by it. Fetch by envelope, clip to county polygons, assign
  county by segment-midpoint spatial join. Some segments (including
  interstates) have null `ROUTE_ID`; exclude them from ranked outputs.
- `ROUTE_ID` decode: char [2] is I/U/S/L (interstate/US/state/local), chars
  [3:7] are the zero-padded route number.
