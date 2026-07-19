#!/usr/bin/env python3
"""
Regional comparison charts for Upper Cumberland county and tract census outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .charts import annotate_source, apply_comma_formatter, save_fig, setup_style
from .manifest import build_region_output_dir, load_region_manifest
from .pipeline import configure_logging


def zscore(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    mean = vals.mean(skipna=True)
    std = vals.std(skipna=True, ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(vals)), index=vals.index, dtype=float)
    return (vals - mean) / std


def minmax_0_100(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    lo = vals.min(skipna=True)
    hi = vals.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(np.full(len(vals), 50.0), index=vals.index, dtype=float)
    return ((vals - lo) / (hi - lo)) * 100.0


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    return pd.read_csv(path)


def _county_short_name(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(", Tennessee", "", regex=False)
        .str.replace(" County", "", regex=False)
        .str.strip()
    )


def compute_region_tract_stress(tract_df: pd.DataFrame) -> pd.DataFrame:
    work = tract_df.copy()
    numeric_cols = [
        "total_population",
        "median_household_income",
        "poverty_rate_pct",
        "median_home_value",
        "median_gross_rent",
        "unemployment_rate_pct",
    ]
    for col in numeric_cols:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    work["county_short_name"] = _county_short_name(work["county_name"])
    work["tract_label"] = (
        work["NAME"]
        .astype(str)
        .str.replace("; Putnam County; Tennessee", "", regex=False)
        .str.replace("; White County; Tennessee", "", regex=False)
        .str.replace("; Overton County; Tennessee", "", regex=False)
        .str.replace("; Fentress County; Tennessee", "", regex=False)
        .str.replace("; Pickett County; Tennessee", "", regex=False)
        .str.replace("; Clay County; Tennessee", "", regex=False)
        .str.replace("; Jackson County; Tennessee", "", regex=False)
        .str.replace("; Smith County; Tennessee", "", regex=False)
        .str.replace("; DeKalb County; Tennessee", "", regex=False)
        .str.replace("; Cannon County; Tennessee", "", regex=False)
        .str.replace("; Warren County; Tennessee", "", regex=False)
        .str.replace("; Van Buren County; Tennessee", "", regex=False)
        .str.replace("; Cumberland County; Tennessee", "", regex=False)
        .str.replace("; Macon County; Tennessee", "", regex=False)
    )
    work["tract_display"] = work["county_short_name"] + " - " + work["tract_label"]
    work["rent_burden"] = np.where(
        work["median_household_income"] > 0,
        (work["median_gross_rent"] * 12.0) / work["median_household_income"],
        np.nan,
    )
    work["poverty_z"] = zscore(work["poverty_rate_pct"])
    work["neg_income_z"] = zscore(-work["median_household_income"])
    work["rent_burden_z"] = zscore(work["rent_burden"])
    work["unemployment_z"] = zscore(work["unemployment_rate_pct"])
    work["regional_tract_stress_proxy"] = work[
        ["poverty_z", "neg_income_z", "rent_burden_z", "unemployment_z"]
    ].mean(axis=1)
    work["regional_tract_stress_index"] = minmax_0_100(work["regional_tract_stress_proxy"]).round(3)
    work["regional_tract_stress_rank"] = (
        work["regional_tract_stress_proxy"].rank(method="min", ascending=False).astype(int)
    )
    return work


def summarize_county_stress(tract_stress_df: pd.DataFrame) -> pd.DataFrame:
    county = (
        tract_stress_df.groupby(
            ["county_name", "county_geoid", "county_fips", "state_fips", "county_slug", "region_slug"],
            as_index=False,
        )
        .agg(
            tract_count=("tract_geoid", "nunique"),
            total_population=("total_population", "sum"),
            mean_tract_stress_proxy=("regional_tract_stress_proxy", "mean"),
            median_tract_stress_proxy=("regional_tract_stress_proxy", "median"),
            max_tract_stress_proxy=("regional_tract_stress_proxy", "max"),
            mean_rent_burden=("rent_burden", "mean"),
            mean_poverty_rate_pct=("poverty_rate_pct", "mean"),
            mean_unemployment_rate_pct=("unemployment_rate_pct", "mean"),
        )
    )
    county["county_short_name"] = _county_short_name(county["county_name"])
    county["county_stress_index"] = minmax_0_100(county["mean_tract_stress_proxy"]).round(3)
    county = county.sort_values("county_stress_index", ascending=False).reset_index(drop=True)
    county["county_stress_rank"] = np.arange(1, len(county) + 1)
    return county


def plot_county_overview(county_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = county_df.sort_values("total_population", ascending=True).copy()
    palette = sns.color_palette("crest", len(work))

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    axes[0].barh(work["county_short_name"], work["total_population"], color=palette, edgecolor="white")
    axes[0].set_title("Upper Cumberland County Population")
    axes[0].set_xlabel("ACS 5-year total population")
    axes[0].set_ylabel("")
    apply_comma_formatter(axes[0], x=True)

    income_work = county_df.sort_values("median_household_income", ascending=True).copy()
    axes[1].barh(
        income_work["county_short_name"],
        income_work["median_household_income"],
        color=sns.color_palette("flare", len(income_work)),
        edgecolor="white",
    )
    axes[1].set_title("Upper Cumberland Median Household Income")
    axes[1].set_xlabel("Median household income (USD)")
    axes[1].set_ylabel("")
    apply_comma_formatter(axes[1], x=True)

    fig.suptitle("Upper Cumberland County Overview", fontsize=20, fontweight="bold", y=0.98)
    annotate_source(axes[0], "Source: ACS 5-year county estimates")
    out = output_dir / "upper_cumberland_county_overview.png"
    save_fig(fig, out, formats)
    return out


def plot_county_hardship_scatter(county_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    fig, ax = plt.subplots(figsize=(12, 9))
    size_scale = county_df["total_population"].astype(float) / county_df["total_population"].astype(float).max()
    sizes = 200 + (size_scale * 1400)
    scatter = ax.scatter(
        county_df["mean_poverty_rate_pct"],
        county_df["mean_unemployment_rate_pct"],
        s=sizes,
        c=county_df["mean_rent_burden"],
        cmap="YlOrRd",
        edgecolors="#1f2937",
        linewidths=0.8,
        alpha=0.9,
    )
    for _, row in county_df.iterrows():
        ax.text(
            float(row["mean_poverty_rate_pct"]) + 0.12,
            float(row["mean_unemployment_rate_pct"]) + 0.02,
            str(row["county_short_name"]),
            fontsize=11,
            color="#0f172a",
        )

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Mean tract rent burden")
    ax.set_title("Upper Cumberland County Hardship Comparison")
    ax.set_xlabel("Mean tract poverty rate (%)")
    ax.set_ylabel("Mean tract unemployment rate (%)")
    ax.grid(alpha=0.25, linestyle="--")
    annotate_source(ax, "Source: ACS 5-year tract estimates aggregated to county")
    out = output_dir / "upper_cumberland_county_hardship_scatter.png"
    save_fig(fig, out, formats)
    return out


def plot_county_stress_index(county_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = county_df.sort_values("county_stress_index", ascending=True).copy()
    colors = sns.color_palette("rocket_r", len(work))
    fig, ax = plt.subplots(figsize=(13, 8.5))
    bars = ax.barh(work["county_short_name"], work["county_stress_index"], color=colors, edgecolor="white")
    ax.set_title("Upper Cumberland County Stress Index")
    ax.set_xlabel("County stress index (0-100)")
    ax.set_ylabel("")
    ax.set_xlim(0, max(100.0, float(work["county_stress_index"].max()) * 1.08))
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for bar, rank in zip(bars, work["county_stress_rank"]):
        ax.text(
            float(bar.get_width()) + 1.0,
            float(bar.get_y()) + float(bar.get_height()) / 2.0,
            f"#{int(rank)}",
            va="center",
            fontsize=10,
            color="#334155",
        )
    annotate_source(ax, "Source: ACS 5-year tract stress proxy aggregated across all regional tracts")
    out = output_dir / "upper_cumberland_county_stress_index.png"
    save_fig(fig, out, formats)
    return out


def plot_top_regional_tract_stress(tract_df: pd.DataFrame, output_dir: Path, formats: List[str], top_n: int = 20) -> Path:
    work = tract_df.sort_values("regional_tract_stress_proxy", ascending=False).head(top_n).copy()
    work = work.sort_values("regional_tract_stress_proxy", ascending=True)
    fig, ax = plt.subplots(figsize=(15, 10))
    colors = sns.color_palette("magma_r", len(work))
    bars = ax.barh(work["tract_display"], work["regional_tract_stress_proxy"], color=colors, edgecolor="white")
    ax.set_title(f"Top {top_n} Upper Cumberland Tracts by Regional Stress")
    ax.set_xlabel("Regional tract stress proxy")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for bar, rank in zip(bars, work["regional_tract_stress_rank"]):
        ax.text(
            float(bar.get_width()) + 0.02,
            float(bar.get_y()) + float(bar.get_height()) / 2.0,
            f"#{int(rank)}",
            va="center",
            fontsize=10,
            color="#334155",
        )
    annotate_source(ax, "Source: ACS 5-year tract estimates with region-wide normalization")
    out = output_dir / "upper_cumberland_top_tract_stress.png"
    save_fig(fig, out, formats)
    return out


def plot_county_population_trends(county_ts_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = county_ts_df.copy()
    work["county_short_name"] = _county_short_name(work["county_name"])
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.lineplot(
        data=work,
        x="acs_year",
        y="total_population",
        hue="county_short_name",
        marker="o",
        linewidth=2.2,
        ax=ax,
    )
    ax.set_title("Upper Cumberland Population Trends by County")
    ax.set_xlabel("ACS 5-year year")
    ax.set_ylabel("Total population")
    apply_comma_formatter(ax, y=True)
    ax.legend(title="County", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    annotate_source(ax, "Source: ACS 5-year county timeseries")
    out = output_dir / "upper_cumberland_population_trends.png"
    save_fig(fig, out, formats)
    return out


def plot_county_income_trends(county_ts_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = county_ts_df.copy()
    work["county_short_name"] = _county_short_name(work["county_name"])
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.lineplot(
        data=work,
        x="acs_year",
        y="median_household_income",
        hue="county_short_name",
        marker="o",
        linewidth=2.2,
        ax=ax,
    )
    ax.set_title("Upper Cumberland Income Trends by County")
    ax.set_xlabel("ACS 5-year year")
    ax.set_ylabel("Median household income (USD)")
    apply_comma_formatter(ax, y=True)
    ax.legend(title="County", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    annotate_source(ax, "Source: ACS 5-year county timeseries")
    out = output_dir / "upper_cumberland_income_trends.png"
    save_fig(fig, out, formats)
    return out


def plot_county_hardship_trends(county_ts_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = county_ts_df.copy()
    work["county_short_name"] = _county_short_name(work["county_name"])
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True)

    sns.lineplot(
        data=work,
        x="acs_year",
        y="poverty_rate_pct",
        hue="county_short_name",
        marker="o",
        linewidth=2.0,
        ax=axes[0],
    )
    axes[0].set_title("Poverty Rate Trend")
    axes[0].set_xlabel("ACS 5-year year")
    axes[0].set_ylabel("Poverty rate (%)")
    axes[0].legend_.remove()

    sns.lineplot(
        data=work,
        x="acs_year",
        y="unemployment_rate_pct",
        hue="county_short_name",
        marker="o",
        linewidth=2.0,
        ax=axes[1],
    )
    axes[1].set_title("Unemployment Rate Trend")
    axes[1].set_xlabel("ACS 5-year year")
    axes[1].set_ylabel("Unemployment rate (%)")
    axes[1].legend(title="County", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    fig.suptitle("Upper Cumberland Hardship Trends", fontsize=20, fontweight="bold", y=0.99)
    annotate_source(axes[0], "Source: ACS 5-year county timeseries")
    out = output_dir / "upper_cumberland_hardship_trends.png"
    save_fig(fig, out, formats)
    return out


def plot_county_race_ethnicity_composition(pl_county_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = pl_county_df.copy()
    work["county_short_name"] = _county_short_name(work["county_name"])
    race_cols = [
        ("white_alone_2020", "White alone"),
        ("black_alone_2020", "Black alone"),
        ("asian_alone_2020", "Asian alone"),
        ("two_or_more_races_2020", "Two+ races"),
        ("hispanic_or_latino_2020", "Hispanic/Latino"),
    ]
    shares = work[["county_short_name", "total_population_2020"]].copy()
    for column, label in race_cols:
        shares[label] = (
            pd.to_numeric(work[column], errors="coerce")
            / pd.to_numeric(work["total_population_2020"], errors="coerce")
            * 100.0
        )

    long_df = shares.melt(
        id_vars=["county_short_name"],
        value_vars=[label for _, label in race_cols],
        var_name="group",
        value_name="share_pct",
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    sns.barplot(
        data=long_df,
        x="share_pct",
        y="county_short_name",
        hue="group",
        orient="h",
        ax=ax,
    )
    ax.set_title("Upper Cumberland Race/Ethnicity Composition")
    ax.set_xlabel("Share of 2020 population (%)")
    ax.set_ylabel("")
    ax.legend(title="Group", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    annotate_source(ax, "Source: 2020 Decennial Census PL 94-171 county totals")
    out = output_dir / "upper_cumberland_race_ethnicity_composition.png"
    save_fig(fig, out, formats)
    return out


def plot_minority_share_heatmap(pl_county_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = pl_county_df.copy()
    work["county_short_name"] = _county_short_name(work["county_name"])
    minority_groups = [
        ("black_alone_2020", "Black alone"),
        ("native_alone_2020", "Native alone"),
        ("asian_alone_2020", "Asian alone"),
        ("pacific_islander_alone_2020", "Pacific Islander"),
        ("other_race_alone_2020", "Other race"),
        ("two_or_more_races_2020", "Two+ races"),
        ("hispanic_or_latino_2020", "Hispanic/Latino"),
    ]
    heatmap = pd.DataFrame({"County": work["county_short_name"]})
    total = pd.to_numeric(work["total_population_2020"], errors="coerce")
    for column, label in minority_groups:
        heatmap[label] = pd.to_numeric(work[column], errors="coerce") / total * 100.0
    heatmap = heatmap.set_index("County").sort_index()

    fig, ax = plt.subplots(figsize=(13.5, 9))
    sns.heatmap(
        heatmap,
        cmap="magma",
        annot=True,
        fmt=".1f",
        linewidths=0.5,
        linecolor="#f3eee4",
        cbar_kws={"label": "Share of county population (%)"},
        ax=ax,
    )
    ax.set_title("Upper Cumberland Minority Share by County", fontsize=20, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    annotate_source(ax, "Source: 2020 Decennial Census PL 94-171 county totals; White-alone excluded from display")
    out = output_dir / "upper_cumberland_minority_share_heatmap.png"
    save_fig(fig, out, formats)
    return out


def build_region_charts(region_slug: str, output_root: Path) -> Dict[str, str]:
    setup_style()
    region_dir = build_region_output_dir(output_root, region_slug)
    combined_dir = region_dir / "combined"
    analysis_dir = region_dir / "analysis"
    graphs_dir = region_dir / "graphs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    county_df = read_csv(combined_dir / "acs_county_summary_all.csv")
    tract_df = read_csv(combined_dir / "acs_tract_profile_all.csv")
    county_ts_df = read_csv(combined_dir / "acs_county_timeseries_all.csv")
    pl_county_df = read_csv(combined_dir / "decennial_pl_county_all.csv")

    county_df["county_short_name"] = _county_short_name(county_df["county_name"])
    county_df["median_household_income"] = pd.to_numeric(county_df["median_household_income"], errors="coerce")
    county_df["total_population"] = pd.to_numeric(county_df["total_population"], errors="coerce")

    tract_stress_df = compute_region_tract_stress(tract_df)
    county_stress_df = summarize_county_stress(tract_stress_df)

    tract_stress_csv = analysis_dir / "upper_cumberland_tract_stress_scores.csv"
    county_stress_csv = analysis_dir / "upper_cumberland_county_stress_summary.csv"
    tract_stress_df.to_csv(tract_stress_csv, index=False)
    county_stress_df.to_csv(county_stress_csv, index=False)

    outputs: Dict[str, str] = {
        "upper_cumberland_tract_stress_scores_csv": str(tract_stress_csv),
        "upper_cumberland_county_stress_summary_csv": str(county_stress_csv),
    }

    output_paths: List[Tuple[str, Path]] = [
        ("upper_cumberland_county_overview", plot_county_overview(county_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_county_hardship_scatter", plot_county_hardship_scatter(county_stress_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_county_stress_index", plot_county_stress_index(county_stress_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_top_tract_stress", plot_top_regional_tract_stress(tract_stress_df, graphs_dir, ["png", "svg"], top_n=20)),
        ("upper_cumberland_population_trends", plot_county_population_trends(county_ts_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_income_trends", plot_county_income_trends(county_ts_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_hardship_trends", plot_county_hardship_trends(county_ts_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_race_ethnicity_composition", plot_county_race_ethnicity_composition(pl_county_df, graphs_dir, ["png", "svg"])),
        ("upper_cumberland_minority_share_heatmap", plot_minority_share_heatmap(pl_county_df, graphs_dir, ["png", "svg"])),
    ]
    for key, png_path in output_paths:
        outputs[f"{key}_png"] = str(png_path)
        outputs[f"{key}_svg"] = str(png_path.with_suffix(".svg"))

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Upper Cumberland regional charts from combined census outputs.")
    parser.add_argument("--county-manifest", default="data/json/upper_cumberland_counties.json", help="County manifest JSON.")
    parser.add_argument("--region-slug", default=None, help="Optional region override.")
    parser.add_argument("--output-root", default="data-output/analytics/census", help="Base census output root.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    region = load_region_manifest(Path(args.county_manifest), expected_region_slug=args.region_slug)
    outputs = build_region_charts(region.region_slug, Path(args.output_root))
    for key in sorted(outputs):
        print(f"{key}: {outputs[key]}")


if __name__ == "__main__":
    main()
