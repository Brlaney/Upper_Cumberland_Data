#!/usr/bin/env python3
"""
Static dashboard generator for Upper Cumberland regional census outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .manifest import build_region_output_dir, load_region_manifest
from .pipeline import configure_logging


def build_region_dashboard(region_slug: str, output_root: Path) -> Dict[str, str]:
    region_dir = build_region_output_dir(output_root, region_slug)
    analysis_dir = region_dir / "analysis"
    graphs_dir = region_dir / "graphs"
    metadata_dir = region_dir / "metadata"
    dashboard_dir = region_dir / "dashboard"
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    batch_manifest = _load_json(metadata_dir / "batch_manifest.json")
    county_stress = _read_csv(analysis_dir / "upper_cumberland_county_stress_summary.csv")
    tract_stress = _read_csv(analysis_dir / "upper_cumberland_tract_stress_scores.csv")

    top_counties = county_stress.sort_values("county_stress_rank").head(5) if not county_stress.empty else pd.DataFrame()
    top_tracts = tract_stress.sort_values("regional_tract_stress_rank").head(15) if not tract_stress.empty else pd.DataFrame()

    charts = [
        ("County Overview", "upper_cumberland_county_overview.png"),
        ("County Stress Index", "upper_cumberland_county_stress_index.png"),
        ("County Hardship Scatter", "upper_cumberland_county_hardship_scatter.png"),
        ("Top Tract Stress", "upper_cumberland_top_tract_stress.png"),
        ("Population Trends", "upper_cumberland_population_trends.png"),
        ("Income Trends", "upper_cumberland_income_trends.png"),
        ("Hardship Trends", "upper_cumberland_hardship_trends.png"),
        ("Race/Ethnicity Composition", "upper_cumberland_race_ethnicity_composition.png"),
        ("Minority Share Heatmap", "upper_cumberland_minority_share_heatmap.png"),
    ]
    outline_assets = _outline_assets(graphs_dir)

    html = _render_html(
        region_slug=region_slug,
        graphs_dir=graphs_dir,
        batch_manifest=batch_manifest,
        charts=charts,
        outline_assets=outline_assets,
        top_counties=top_counties,
        top_tracts=top_tracts,
    )
    index_path = dashboard_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")
    return {"dashboard_index_html": str(index_path)}


def _render_html(
    *,
    region_slug: str,
    graphs_dir: Path,
    batch_manifest: Dict[str, object],
    charts: List[tuple[str, str]],
    outline_assets: List[tuple[str, str]],
    top_counties: pd.DataFrame,
    top_tracts: pd.DataFrame,
) -> str:
    chart_cards = []
    for title, filename in charts:
        path = graphs_dir / filename
        if not path.exists():
            continue
        rel = f"../graphs/{filename}"
        chart_cards.append(
            f"""
            <section class="chart-card">
              <h3>{title}</h3>
              <img src="{rel}" alt="{title}" />
            </section>
            """
        )
    asset_cards = []
    for label, rel in outline_assets:
        asset_cards.append(f'<li><a href="{rel}">{label}</a></li>')
    design_assets = (
        f"""
        <section class="table-card">
          <h3>Blank County Outline Assets</h3>
          <ul class="asset-list">
            {''.join(asset_cards)}
          </ul>
        </section>
        """
        if asset_cards
        else ""
    )

    counties_table = _html_table(
        top_counties,
        [
            ("county_stress_rank", "Rank"),
            ("county_short_name", "County"),
            ("county_stress_index", "Stress Index"),
            ("mean_poverty_rate_pct", "Mean Poverty %"),
            ("mean_unemployment_rate_pct", "Mean Unemployment %"),
            ("mean_rent_burden", "Mean Rent Burden"),
        ],
        float_cols={"county_stress_index", "mean_poverty_rate_pct", "mean_unemployment_rate_pct"},
        float3_cols={"mean_rent_burden"},
    )
    tracts_table = _html_table(
        top_tracts,
        [
            ("regional_tract_stress_rank", "Rank"),
            ("county_short_name", "County"),
            ("tract_label", "Census Tract"),
            ("regional_tract_stress_index", "Stress Index"),
            ("poverty_rate_pct", "Poverty %"),
            ("unemployment_rate_pct", "Unemployment %"),
            ("rent_burden", "Rent Burden"),
        ],
        float_cols={"regional_tract_stress_index", "poverty_rate_pct", "unemployment_rate_pct"},
        float3_cols={"rent_burden"},
    )

    pass_count = batch_manifest.get("county_status_summary", {}).get("pass", "n/a") if batch_manifest else "n/a"
    acs_year = batch_manifest.get("selected_years", {}).get("acs5", "n/a") if batch_manifest else "n/a"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Upper Cumberland Regional Census Dashboard</title>
  <style>
    :root {{
      --bg: #f6f3ec;
      --panel: #fffdf9;
      --ink: #172033;
      --muted: #5d6472;
      --line: #dfd6c7;
      --accent: #7c2d12;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Georgia, 'Times New Roman', serif; background: linear-gradient(180deg, #f9f7f1 0%, var(--bg) 100%); color: var(--ink); }}
    .shell {{ max-width: 1440px; margin: 0 auto; padding: 28px 24px 48px; }}
    .hero {{ background: var(--panel); border: 1px solid var(--line); border-radius: 22px; padding: 24px 28px; margin-bottom: 22px; box-shadow: 0 10px 30px rgba(23, 32, 51, 0.06); }}
    .hero h1 {{ margin: 0 0 8px; font-size: 44px; line-height: 1.05; }}
    .hero p {{ margin: 0; color: var(--muted); font-size: 18px; }}
    .meta {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 20px; }}
    .meta-card {{ background: #f8f3ea; border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; }}
    .meta-card .label {{ font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }}
    .meta-card .value {{ margin-top: 6px; font-size: 28px; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }}
    .chart-card, .table-card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 18px; box-shadow: 0 10px 24px rgba(23, 32, 51, 0.05); }}
    .chart-card h3, .table-card h3 {{ margin: 0 0 14px; font-size: 24px; }}
    .chart-card img {{ width: 100%; height: auto; display: block; border-radius: 12px; border: 1px solid #ebe4d8; background: white; }}
    .asset-list {{ margin: 0; padding-left: 20px; }}
    .asset-list li {{ margin: 0 0 8px; }}
    .asset-list a {{ color: var(--accent); text-decoration: none; }}
    .asset-list a:hover {{ text-decoration: underline; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 10px 8px; border-bottom: 1px solid #ece4d8; text-align: left; font-size: 14px; }}
    th {{ color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; font-size: 12px; }}
    .note {{ margin-top: 18px; color: var(--muted); font-size: 14px; }}
    @media (max-width: 1080px) {{
      .grid, .meta {{ grid-template-columns: 1fr; }}
      .hero h1 {{ font-size: 34px; }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <h1>Upper Cumberland Regional Census Dashboard</h1>
      <p>County comparison and tract stress outputs built from the latest available Census vintages for the 14-county Upper Cumberland region.</p>
      <div class="meta">
        <div class="meta-card">
          <div class="label">Region</div>
          <div class="value">{region_slug.replace('_', ' ').title()}</div>
        </div>
        <div class="meta-card">
          <div class="label">Counties Passed</div>
          <div class="value">{pass_count}</div>
        </div>
        <div class="meta-card">
          <div class="label">ACS Vintage</div>
          <div class="value">{acs_year}</div>
        </div>
      </div>
    </section>
    <section class="grid">
      {''.join(chart_cards)}
      {design_assets}
      <section class="table-card">
        <h3>Highest Stress Counties</h3>
        {counties_table}
      </section>
      <section class="table-card">
        <h3>Highest Stress Tracts</h3>
        {tracts_table}
      </section>
    </section>
    <p class="note">Dashboard output is static HTML referencing the generated regional chart PNGs in the sibling <code>graphs</code> directory.</p>
  </main>
</body>
</html>
"""


def _html_table(
    df: pd.DataFrame,
    columns: List[tuple[str, str]],
    *,
    float_cols: set[str] | None = None,
    float3_cols: set[str] | None = None,
) -> str:
    if df.empty:
        return "<p>No data available.</p>"
    float_cols = float_cols or set()
    float3_cols = float3_cols or set()
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for key, _label in columns:
            value = row.get(key, "")
            if key in float_cols and pd.notna(value):
                value = f"{float(value):.2f}"
            elif key in float3_cols and pd.notna(value):
                value = f"{float(value):.3f}"
            elif pd.isna(value):
                value = ""
            cells.append(f"<td>{value}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _outline_assets(graphs_dir: Path) -> List[tuple[str, str]]:
    assets: List[tuple[str, str]] = []
    combined = graphs_dir / "upper_cumberland_county_outlines_blank.svg"
    if combined.exists():
        assets.append(("Regional county outlines (SVG)", "../graphs/upper_cumberland_county_outlines_blank.svg"))
    combined_png = graphs_dir / "upper_cumberland_county_outlines_blank.png"
    if combined_png.exists():
        assets.append(("Regional county outlines (PNG)", "../graphs/upper_cumberland_county_outlines_blank.png"))
    blank_dir = graphs_dir / "blank_county_outlines"
    if blank_dir.exists():
        for path in sorted(blank_dir.glob("*_county_outline_blank.svg")):
            label = path.stem.replace("_county_outline_blank", "").replace("_", " ").title()
            assets.append((f"{label} county outline (SVG)", f"../graphs/blank_county_outlines/{path.name}"))
    return assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a static Upper Cumberland regional census dashboard.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--region-slug", default=None, help="Optional region override.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    outputs = build_region_dashboard(region.region_slug, Path(args.output_root))
    for key in sorted(outputs):
        print(f"{key}: {outputs[key]}")


if __name__ == "__main__":
    main()
