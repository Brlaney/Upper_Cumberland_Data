# Data dictionary

Schemas for every generated dataset, so a human or an AI assistant can work
with the outputs without reverse-engineering the pipeline. All data is public
aggregate data from the U.S. Census Bureau and TDOT.

Everything below lives under `data-output/` (gitignored — regenerate with the
commands in the README).

## Conventions

- **Twin outputs**: every processed table is written as both `.csv` and `.json`
  (records-oriented). Same schema, pick whichever is convenient.
- **Join keys** (present on nearly every census table):
  - `county_geoid` — 5-digit county GEOID (state FIPS + county FIPS, e.g. `47141` = Putnam)
  - `tract_geoid` — 11-digit tract GEOID (`county_geoid` + 6-digit tract code)
  - `vtd_geoid` — county GEOID + VTD code (voting-district *geography* from the
    public 2020 Decennial redistricting file — population counts, not voters)
  - `county_slug` / `region_slug` — lowercase snake_case names matching
    `data/json/upper_cumberland_counties.json` (`region_slug` is always
    `upper_cumberland`)
- **Vintage columns**: `acs_year`, `cbp_year`, `pep_year` state the survey year
  of each row. ACS values are 5-year estimates ending in that year.
- **Rates**: any `*_rate_pct` column is a derived percentage (0–100), computed
  by the pipeline, e.g. `unemployment_rate_pct = unemployed / labor_force * 100`.
- **Counts**: `*_count` columns are ACS person counts (subject to sampling
  error; margins of error are not carried through).
- **Region-combined tables** (`regions/upper_cumberland/combined/*_all.*`) are
  the per-county tables stacked, with six identity columns prepended:
  `county_name, county_geoid, county_fips, state_fips, county_slug, region_slug`.

## Directory map

```
data-output/analytics/census/
├── processed/                      # Putnam-only pipeline outputs (single-county run)
├── by_county/<slug>/processed/     # Same schemas, one dir per county (14 counties)
├── by_county/<slug>/metadata/      # Run manifest, freshness + accuracy reports
├── regions/upper_cumberland/
│   ├── combined/                   # All 14 counties stacked (*_all.csv/json)
│   ├── analysis/                   # Regional stress index outputs
│   ├── graphs/                     # Rendered charts + choropleth map assets
│   ├── dashboard/                  # Static HTML dashboard
│   └── metadata/                   # Batch manifest, per-county run status
├── analysis/                       # Putnam tract statistics (correlations, regression)
├── full/                           # Full ACS variable extracts (long format)
└── graphs/                         # Putnam-only charts
data-output/analytics/transportation/upper_cumberland/
├── graphs/                         # Transportation maps (SVG + PNG)
└── analysis/                       # Ranked traffic CSVs
```

## Census tables (per-county and `_all` region variants)

### acs_county_summary — one row per county × ACS year (latest year only)
| Column | Meaning |
|---|---|
| `NAME` | Census geography label ("Putnam County, Tennessee") |
| `total_population` | ACS total population (B01003) |
| `median_age` | Median age in years |
| `median_household_income` | Dollars |
| `poverty_count` | Persons below poverty level |
| `median_home_value` | Owner-occupied median value, dollars |
| `median_gross_rent` | Dollars/month |
| `labor_force`, `unemployed` | Civilian labor force counts |
| `education_base_population_25_plus` | Denominator for education shares |
| `bachelors_count`, `masters_count`, `professional_degree_count`, `doctorate_count` | Highest-degree counts, age 25+ |
| `bachelors_plus_count` | Sum of the four degree counts |
| `white_count`, `black_count`, `asian_count`, `hispanic_count` | Race alone / Hispanic-any-race counts |
| `state`, `county` | Raw FIPS parts as returned by the API |
| `acs_year` | Vintage (5-year estimates ending this year) |
| `unemployment_rate_pct`, `poverty_rate_pct`, `bachelors_plus_rate_pct` | Derived percentages |

### acs_county_timeseries — one row per county × year (multi-year)
Subset of the summary columns (`total_population`, `median_household_income`,
`poverty_count`, `median_home_value`, `labor_force`, `unemployed` + derived
rates), repeated across every available ACS year. Use for trend charts.

### acs_tract_profile — one row per census tract (latest ACS year)
Same measures as the county summary (minus education) at tract level, plus
`tract` (6-digit code) and `tract_geoid` (11-digit join key).

### cbp_county_naics — County Business Patterns, one row per county × NAICS sector
| Column | Meaning |
|---|---|
| `NAICS2017`, `NAICS2017_LABEL` | Sector code ("00" = all sectors) and label |
| `ESTAB` | Establishment count |
| `EMP` | Mid-March employees |
| `PAYANN` | Annual payroll, $1,000s |
| `LFO`, `EMPSZES` | Legal form of org / establishment-size class codes |
| `cbp_year` | Vintage |

### decennial_pl_county / decennial_pl_vtd — 2020 Census redistricting (PL 94-171)
Exact counts (not estimates): `total_population_2020`, race-alone counts
(`white_alone_2020`, `black_alone_2020`, `native_alone_2020`,
`asian_alone_2020`, `pacific_islander_alone_2020`, `other_race_alone_2020`,
`two_or_more_races_2020`), `hispanic_or_latino_2020`,
`non_hispanic_white_alone_2020`. The VTD variant (Putnam `processed/` only)
adds `vtd` + `vtd_geoid` — these are geographic subdivisions with population
counts, nothing individual-level.

### pep_county_timeseries — Population Estimates Program
One row per county × `pep_year`; single measure `POP` (annual population
estimate). Bridges the years between decennial censuses.

### gazetteer_land_water — Census gazetteer areas
`land_area_m2`, `water_area_m2` and km² equivalents, one row per county.
Used to derive `population_density_per_km2` in the county profile.

### county_profile — one wide row per county
Join of acs_county_summary + gazetteer (columns prefixed `gazetteer_`) +
decennial 2020 counts + latest PEP (`pep_latest_year`, `pep_latest_population`)
+ `population_density_per_km2`. The single-county Putnam variant is
`processed/putnam_county_profile.csv`.

## Regional analysis (`regions/upper_cumberland/analysis/`)

### upper_cumberland_tract_stress_scores — one row per tract, all 14 counties
Extends acs_tract_profile with the stress-index computation:
| Column | Meaning |
|---|---|
| `rent_burden` | `median_gross_rent * 12 / median_household_income` |
| `poverty_z`, `neg_income_z`, `rent_burden_z`, `unemployment_z` | Regional z-scores (income sign-flipped so higher = worse) |
| `regional_tract_stress_proxy` | Mean of the four z-scores |
| `regional_tract_stress_index` | Proxy rescaled 0–100 across the region |
| `regional_tract_stress_rank` | 1 = most economically stressed tract in the region |
| `tract_label`, `tract_display`, `county_short_name` | Chart-friendly labels |

### upper_cumberland_county_stress_summary — one row per county
Tract-count, population, mean/median/max tract stress proxy, mean rent burden
/ poverty / unemployment, `county_stress_index` (0–100), `county_stress_rank`
(1 = most stressed county).

## Putnam tract statistics (`analysis/`)

`tract_descriptive_stats.csv`, `tract_correlations_{pearson,spearman}.csv` (+
`_pvalues` twins), `tract_outliers_zscore.csv`, `regression_results.csv`, and
`statistical_summary.json` — standard scipy outputs over the Putnam tract
profile; row/column names are the acs_tract_profile measure columns.

## Full ACS extracts (`full/`) — every variable, long format

`acs5_profile/` (Data Profile, DP* variables) and `acs5_subject/` (Subject
tables, S* variables), each with `<year>_county.csv` and `<year>_tract.csv`.
**Long format** — one row per geography × variable:

```
dataset, acs_year, geography_level, geoid, geography_name,
variable_code, variable_label, value
```

`variable_label` is the full human-readable Census label, so these files are
self-describing — filter on `variable_code` (e.g. `DP03_0062E`) or search
`variable_label`. `full/manifest.csv` lists every extract file with its
variable and row counts and fetch timestamp.

## Transportation (`transportation/upper_cumberland/analysis/`)

### uc_top_aadt_segments — 40 busiest road segments region-wide
| Column | Meaning |
|---|---|
| `rank` | 1 = highest AADT |
| `county` | Assigned geometrically (segment midpoint), **not** from TDOT's unreliable `COUNTY_NUMBER` |
| `route_label` | Decoded from `ROUTE_ID` ("I-40", "US-70", "SR-111") |
| `ROUTE_ID` | Raw TDOT id; char [2] is I/U/S/L, chars [3:7] the route number |
| `AADT`, `aadt_year` | Annual Average Daily Traffic (vehicles/day) and count year (mostly 2024–2025) |
| `functional_class` | FHWA class 1–7 (1 Interstate … 7 Local) |
| `segment_miles`, `vmt` | Segment length; daily vehicle-miles traveled |
| `single_unit_truck_pct`, `multi_unit_truck_pct` | Truck shares of AADT, percent |

### uc_county_traffic_summary — one row per county
`segments`, `road_miles`, `interstate_miles`, `arterial_miles` (FHWA classes
2–4), `daily_vmt`, `max_aadt`, `max_aadt_route`. Segments with null
`ROUTE_ID` are excluded from `max_aadt`/ranked outputs (TDOT leaves some
segments, including interstates, unnamed).

## Run metadata (`metadata/` dirs)

- `run_manifest.json` — when the run happened, which years were selected vs
  latest available, and the path of every output it wrote.
- `data_freshness_report.json` / `data_accuracy_validation.json` — per-dataset
  vintage checks and sanity validations.
- `regions/.../metadata/batch_manifest.json` + `county_run_status.{csv,json}` —
  batch-level equivalent: per-county success/failure and output paths.
