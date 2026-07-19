#!/usr/bin/env python3
"""
Generate publication-style charts from Putnam Census pipeline outputs.

Usage:
    python -m apps.analytics.census.charts
    python -m apps.analytics.census.charts --input-dir data-output/analytics/census/processed --output-dir data-output/analytics/census/graphs
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from scipy import stats


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk", palette="colorblind")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Serif",
            "axes.titleweight": "bold",
            "axes.labelweight": "regular",
            "svg.fonttype": "none",
        }
    )


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def annotate_source(ax: plt.Axes, source_text: str) -> None:
    ax.text(
        0.99,
        -0.18,
        source_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="dimgray",
    )


def save_fig(fig: plt.Figure, path: Path, formats: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    base = path.with_suffix("")
    for fmt in formats:
        fig.savefig(base.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)


def apply_comma_formatter(ax: plt.Axes, x: bool = False, y: bool = False) -> None:
    formatter = StrMethodFormatter("{x:,.0f}")
    if x:
        ax.xaxis.set_major_formatter(formatter)
    if y:
        ax.yaxis.set_major_formatter(formatter)


def plot_population_income_trends(
    acs_ts: pd.DataFrame, pep_ts: pd.DataFrame, output_dir: Path, formats: List[str]
) -> Path:
    fig, ax1 = plt.subplots(figsize=(12, 7))
    acs_label = "ACS 5-year population"
    pep_label = "PEP annual estimate (Population Estimates Program)"
    mhi_label = "Median household income"

    if not acs_ts.empty:
        sns.lineplot(
            data=acs_ts,
            x="acs_year",
            y="total_population",
            marker="o",
            linewidth=2.5,
            color="#1f77b4",
            label=acs_label,
            ax=ax1,
            legend=False,
        )
    if not pep_ts.empty:
        sns.lineplot(
            data=pep_ts,
            x="pep_year",
            y="POP",
            marker="s",
            linewidth=2.0,
            color="#2ca02c",
            linestyle="--",
            label=pep_label,
            ax=ax1,
            legend=False,
        )
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Population", labelpad=16)
    ax1.set_title("Putnam County, TN: Population and Income Trends")
    if not acs_ts.empty:
        ax1.set_xticks(sorted(acs_ts["acs_year"].dropna().astype(int).unique().tolist()))
    apply_comma_formatter(ax1, y=True)

    ax2 = ax1.twinx()
    if not acs_ts.empty and "median_household_income" in acs_ts.columns:
        sns.lineplot(
            data=acs_ts,
            x="acs_year",
            y="median_household_income",
            marker="D",
            linewidth=2.2,
            color="#d62728",
            label=mhi_label,
            ax=ax2,
            legend=False,
        )
    ax2.set_ylabel("Median Household Income (USD)", labelpad=16)
    apply_comma_formatter(ax2, y=True)

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", marker="o", linewidth=2.5, label=acs_label),
        Line2D([0], [0], color="#2ca02c", marker="s", linestyle="--", linewidth=2.0, label=pep_label),
        Line2D([0], [0], color="#d62728", marker="D", linewidth=2.2, label=mhi_label),
    ]
    ax1.legend(handles=legend_handles, loc="best", frameon=True)
    annotate_source(ax1, "Source: U.S. Census Bureau ACS 5-year and PEP APIs")

    out = output_dir / "figure_01_population_income_trends.png"
    save_fig(fig, out, formats)
    return out


def plot_tract_income_distribution(tract_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    valid = tract_df.dropna(subset=["median_household_income"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.histplot(
        valid["median_household_income"],
        bins=12,
        kde=True,
        color="#4c78a8",
        edgecolor="white",
        ax=axes[0],
    )
    axes[0].set_title("Distribution of Tract-Level Median Household Income")
    axes[0].set_xlabel("Median household income (USD)")
    axes[0].set_ylabel("Number of census tracts")
    apply_comma_formatter(axes[0], x=True)

    sns.boxplot(
        y=valid["median_household_income"],
        color="#72b7b2",
        width=0.4,
        ax=axes[1],
    )
    axes[1].set_title("Income Dispersion Across Tracts")
    axes[1].set_ylabel("Median household income (USD)")
    axes[1].set_xlabel("")
    apply_comma_formatter(axes[1], y=True)

    annotate_source(axes[0], "Source: ACS 5-year tract estimates")
    out = output_dir / "figure_02_tract_income_distribution.png"
    save_fig(fig, out, formats)
    return out


def plot_county_race_composition(pl_county: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    row = pl_county.iloc[0].to_dict()
    counts = {
        "White alone": row.get("white_alone_2020", np.nan),
        "Black alone": row.get("black_alone_2020", np.nan),
        "Native alone": row.get("native_alone_2020", np.nan),
        "Asian alone": row.get("asian_alone_2020", np.nan),
        "Pacific Islander alone": row.get("pacific_islander_alone_2020", np.nan),
        "Other race alone": row.get("other_race_alone_2020", np.nan),
        "Two or more races": row.get("two_or_more_races_2020", np.nan),
        "Hispanic or Latino": row.get("hispanic_or_latino_2020", np.nan),
    }
    race_df = pd.DataFrame(
        {"group": list(counts.keys()), "count": pd.to_numeric(list(counts.values()), errors="coerce")}
    ).dropna()
    total = float(row.get("total_population_2020", np.nan))
    race_df["pct"] = (race_df["count"] / total) * 100.0
    race_df.sort_values("count", ascending=True, inplace=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(race_df["group"], race_df["count"], color=sns.color_palette("Set2", len(race_df)))
    ax.set_xlabel("Population count (2020)")
    ax.set_ylabel("")
    ax.set_title("Putnam County, TN: 2020 Decennial Race/Ethnicity Composition")
    apply_comma_formatter(ax, x=True)

    for bar, pct in zip(bars, race_df["pct"]):
        ax.text(
            bar.get_width() + max(race_df["count"]) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            va="center",
            fontsize=10,
        )
    annotate_source(ax, "Source: 2020 Decennial Census PL 94-171")
    out = output_dir / "figure_03_county_race_composition.png"
    save_fig(fig, out, formats)
    return out


def plot_income_vs_poverty_scatter(tract_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    cols = ["median_household_income", "poverty_rate_pct"]
    valid = tract_df.dropna(subset=cols).copy()
    x = valid["median_household_income"].astype(float)
    y = valid["poverty_rate_pct"].astype(float)
    slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
    x_line = np.linspace(float(x.min()), float(x.max()), 200)
    y_line = intercept + slope * x_line

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=valid,
        x="median_household_income",
        y="poverty_rate_pct",
        s=85,
        alpha=0.8,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.6,
        ax=ax,
    )
    ax.plot(x_line, y_line, color="#d62728", linewidth=2.2, label="OLS trend line")
    ax.set_title("Tract-Level Income vs. Poverty Relationship")
    ax.set_xlabel("Median household income (USD)")
    ax.set_ylabel("Poverty rate (%)")
    ax.legend(loc="best")
    apply_comma_formatter(ax, x=True)
    ax.text(
        0.02,
        0.98,
        f"r = {r_value:.3f}\np = {p_value:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "gray"},
        fontsize=10,
    )
    annotate_source(ax, "Source: ACS 5-year tract estimates")
    out = output_dir / "figure_04_tract_income_vs_poverty.png"
    save_fig(fig, out, formats)
    return out


def plot_cbp_top_industries(cbp_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = cbp_df.copy()
    work["NAICS2017"] = work["NAICS2017"].astype(str)
    work["EMP"] = pd.to_numeric(work["EMP"], errors="coerce")
    work = work[work["NAICS2017"].str.len() == 2]
    work = work[work["NAICS2017"] != "00"]
    work = work.dropna(subset=["EMP", "NAICS2017_LABEL"]).copy()
    work = work.sort_values("EMP", ascending=False).head(12).sort_values("EMP", ascending=True)
    work["NAICS2017_LABEL"] = (
        work["NAICS2017_LABEL"]
        .astype(str)
        .replace(
            {
                "Administrative and support and waste management and remediation services": "Waste Management & remediation"
            }
        )
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(work["NAICS2017_LABEL"], work["EMP"], color=sns.color_palette("viridis", len(work)))
    ax.set_xlabel("Employment (establishments with paid employees)")
    ax.set_ylabel("Industry (NAICS 2-digit)")
    ax.set_title("Top Putnam County Industries by Employment (CBP)")
    apply_comma_formatter(ax, x=True)
    annotate_source(ax, "Source: County Business Patterns (CBP)")
    out = output_dir / "figure_05_cbp_top_industries.png"
    save_fig(fig, out, formats)
    return out


def plot_tract_correlation_heatmap(tract_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    candidate = [
        "total_population",
        "median_household_income",
        "poverty_rate_pct",
        "median_home_value",
        "median_gross_rent",
        "unemployment_rate_pct",
        "hispanic_count",
    ]
    cols = [c for c in candidate if c in tract_df.columns]
    corr = tract_df[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        square=False,
        linewidths=0.9,
        annot_kws={"size": 11},
        cbar_kws={"shrink": 0.9, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Correlation Structure of Tract-Level Putnam Indicators")
    ax.tick_params(axis="x", rotation=30, labelsize=11)
    ax.tick_params(axis="y", rotation=0, labelsize=11)
    annotate_source(ax, "Source: ACS 5-year tract estimates")
    out = output_dir / "figure_06_tract_correlation_heatmap.png"
    save_fig(fig, out, formats)
    return out


def plot_vtd_population_rank(vtd_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    work = vtd_df.copy()
    work["total_population_2020"] = pd.to_numeric(work["total_population_2020"], errors="coerce")
    work = work.dropna(subset=["total_population_2020"]).sort_values("total_population_2020", ascending=False).head(15)
    work = work.sort_values("total_population_2020", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    labels = work["NAME"].astype(str).str.replace(", Putnam County, Tennessee", "", regex=False)
    ax.barh(labels, work["total_population_2020"], color=sns.color_palette("mako", len(work)))
    ax.set_xlabel("Population (2020)")
    ax.set_ylabel("Voting district")
    ax.set_title("Largest Putnam Voting Districts by Population (Top 15)")
    apply_comma_formatter(ax, x=True)
    annotate_source(ax, "Source: 2020 Decennial Census PL 94-171")
    out = output_dir / "figure_07_vtd_population_rank.png"
    save_fig(fig, out, formats)
    return out


def _short_place_label(value: str) -> str:
    text = str(value)
    text = text.replace(", Putnam County, Tennessee", "")
    text = text.replace("Census Tract ", "Tract ")
    return text


def plot_population_source_comparison(
    acs_ts: pd.DataFrame,
    pep_ts: pd.DataFrame,
    pl_county: pd.DataFrame,
    output_dir: Path,
    formats: List[str],
) -> Path:
    records: List[Dict[str, float]] = []

    if not acs_ts.empty and {"acs_year", "total_population"}.issubset(acs_ts.columns):
        row = acs_ts.sort_values("acs_year").iloc[-1]
        records.append({"source": f"ACS 5-year ({int(row['acs_year'])})", "population": float(row["total_population"])})
    if not pep_ts.empty and {"pep_year", "POP"}.issubset(pep_ts.columns):
        row = pep_ts.sort_values("pep_year").iloc[-1]
        records.append(
            {"source": f"PEP annual estimate ({int(row['pep_year'])})", "population": float(row["POP"])}
        )
    if not pl_county.empty and "total_population_2020" in pl_county.columns:
        value = float(pd.to_numeric(pl_county.iloc[0]["total_population_2020"], errors="coerce"))
        if np.isfinite(value):
            records.append({"source": "Decennial PL (2020)", "population": value})

    comp = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(12, 7))
    if comp.empty:
        ax.text(0.5, 0.5, "No comparable population records available.", ha="center", va="center")
        ax.set_axis_off()
        out = output_dir / "figure_08_population_source_comparison.png"
        save_fig(fig, out, formats)
        return out
    bars = ax.bar(comp["source"], comp["population"], color=["#1f77b4", "#2ca02c", "#ff7f0e"][: len(comp)])
    ax.set_title("Population Comparison Across Census Sources")
    ax.set_xlabel("Source")
    ax.set_ylabel("Population")
    apply_comma_formatter(ax, y=True)
    for bar, val in zip(bars, comp["population"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    annotate_source(ax, "Source: ACS 5-year, PEP, and 2020 Decennial PL APIs")

    out = output_dir / "figure_08_population_source_comparison.png"
    save_fig(fig, out, formats)
    return out


def _prepare_growth(
    df: pd.DataFrame, year_col: str, value_col: str, series_name: str
) -> pd.DataFrame:
    if df.empty or year_col not in df.columns or value_col not in df.columns:
        return pd.DataFrame()
    out = df[[year_col, value_col]].dropna().copy()
    out[year_col] = pd.to_numeric(out[year_col], errors="coerce")
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.dropna().sort_values(year_col)
    out["yoy_change"] = out[value_col].diff()
    out["yoy_change_pct"] = out[value_col].pct_change() * 100.0
    out["series"] = series_name
    return out.dropna(subset=["yoy_change", "yoy_change_pct"])


def plot_population_growth_rates(acs_ts: pd.DataFrame, pep_ts: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    acs_growth = _prepare_growth(acs_ts, "acs_year", "total_population", "ACS 5-year")
    pep_growth = _prepare_growth(pep_ts, "pep_year", "POP", "PEP annual")
    growth = pd.concat([acs_growth, pep_growth], ignore_index=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    if growth.empty:
        axes[0].text(0.5, 0.5, "Insufficient observations for year-over-year growth.", ha="center", va="center")
        axes[0].set_axis_off()
        axes[1].set_axis_off()
        out = output_dir / "figure_09_population_growth_rates.png"
        save_fig(fig, out, formats)
        return out
    palette = {"ACS 5-year": "#1f77b4", "PEP annual": "#2ca02c"}
    marker_map = {"ACS 5-year": "o", "PEP annual": "s"}

    for series_name, frame in growth.groupby("series"):
        year_col = "acs_year" if series_name == "ACS 5-year" else "pep_year"
        axes[0].plot(
            frame[year_col],
            frame["yoy_change"],
            marker=marker_map.get(series_name, "o"),
            linewidth=2.2,
            color=palette.get(series_name, "#333333"),
            label=series_name,
        )
        axes[1].plot(
            frame[year_col],
            frame["yoy_change_pct"],
            marker=marker_map.get(series_name, "o"),
            linewidth=2.2,
            color=palette.get(series_name, "#333333"),
            label=series_name,
        )

    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Population Year-over-Year Change")
    axes[0].set_ylabel("Change in people")
    apply_comma_formatter(axes[0], y=True)
    axes[0].legend(loc="best")

    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Change (%)")
    axes[1].yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    axes[1].legend(loc="best")
    annotate_source(axes[1], "Source: ACS 5-year and PEP APIs")

    out = output_dir / "figure_09_population_growth_rates.png"
    save_fig(fig, out, formats)
    return out


def plot_tract_extremes(tract_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    needed = {"NAME", "median_household_income", "poverty_rate_pct"}
    work = tract_df.dropna(subset=[c for c in needed if c in tract_df.columns]).copy()
    work["median_household_income"] = pd.to_numeric(work["median_household_income"], errors="coerce")
    work["poverty_rate_pct"] = pd.to_numeric(work["poverty_rate_pct"], errors="coerce")
    work = work.dropna(subset=["median_household_income", "poverty_rate_pct"])
    work["tract_label"] = work["NAME"].astype(str).map(_short_place_label)

    fig, axes = plt.subplots(1, 2, figsize=(17, 8))
    if work.empty:
        axes[0].text(0.5, 0.5, "No tract records available.", ha="center", va="center")
        axes[0].set_axis_off()
        axes[1].set_axis_off()
        out = output_dir / "figure_10_tract_extremes_income_poverty.png"
        save_fig(fig, out, formats)
        return out

    low_income = work.nsmallest(8, "median_household_income").sort_values("median_household_income", ascending=True)
    high_poverty = work.nlargest(8, "poverty_rate_pct").sort_values("poverty_rate_pct", ascending=True)

    axes[0].barh(low_income["tract_label"], low_income["median_household_income"], color="#4c78a8")
    axes[0].set_title("Lowest-Income Tracts")
    axes[0].set_xlabel("Median household income (USD)")
    axes[0].set_ylabel("Census tract")
    apply_comma_formatter(axes[0], x=True)

    axes[1].barh(high_poverty["tract_label"], high_poverty["poverty_rate_pct"], color="#e45756")
    axes[1].set_title("Highest Poverty-Rate Tracts")
    axes[1].set_xlabel("Poverty rate (%)")
    axes[1].set_ylabel("")
    axes[1].xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))

    annotate_source(axes[0], "Source: ACS 5-year tract estimates")
    out = output_dir / "figure_10_tract_extremes_income_poverty.png"
    save_fig(fig, out, formats)
    return out


def plot_tract_population_income_bubble(tract_df: pd.DataFrame, output_dir: Path, formats: List[str]) -> Path:
    cols = ["median_household_income", "total_population", "poverty_rate_pct"]
    work = tract_df.dropna(subset=[c for c in cols if c in tract_df.columns]).copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=cols)
    fig, ax = plt.subplots(figsize=(12, 8))
    if work.empty:
        ax.text(0.5, 0.5, "No tract records available.", ha="center", va="center")
        ax.set_axis_off()
        out = output_dir / "figure_11_tract_income_population_bubble.png"
        save_fig(fig, out, formats)
        return out

    pop = work["total_population"].to_numpy(dtype=float)
    pmin = float(np.min(pop))
    pmax = float(np.max(pop))
    if pmax > pmin:
        sizes = 120 + ((pop - pmin) / (pmax - pmin)) * 880
    else:
        sizes = np.full_like(pop, 300.0)

    sc = ax.scatter(
        work["median_household_income"],
        work["total_population"],
        c=work["poverty_rate_pct"],
        s=sizes,
        cmap="YlOrRd",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.7,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Poverty rate (%)")
    cbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))

    ax.set_title("Tract Income, Population Size, and Poverty Burden")
    ax.set_xlabel("Median household income (USD)")
    ax.set_ylabel("Total population")
    apply_comma_formatter(ax, x=True, y=True)
    annotate_source(ax, "Source: ACS 5-year tract estimates")

    out = output_dir / "figure_11_tract_income_population_bubble.png"
    save_fig(fig, out, formats)
    return out


def parse_formats(raw: str) -> List[str]:
    allowed = {"png", "svg", "pdf"}
    formats = [item.strip().lower().lstrip(".") for item in raw.split(",") if item.strip()]
    if not formats:
        return ["png", "svg"]
    bad = [fmt for fmt in formats if fmt not in allowed]
    if bad:
        raise ValueError(f"Unsupported format(s): {bad}. Allowed: {sorted(allowed)}")
    # Preserve order while deduplicating.
    return list(dict.fromkeys(formats))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-style Putnam Census charts.")
    parser.add_argument(
        "--input-dir",
        default="data-output/analytics/census/processed",
        help="Directory of pipeline CSV outputs",
    )
    parser.add_argument(
        "--output-dir",
        default="data-output/analytics/census/graphs",
        help="Directory to save figures",
    )
    parser.add_argument(
        "--formats",
        default="png,svg",
        help="Comma-separated output formats (png,svg,pdf). Default: png,svg",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    setup_style()
    logger = logging.getLogger(__name__)
    formats = parse_formats(args.formats)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    acs_ts = read_csv(input_dir / "acs_county_timeseries.csv")
    pep_ts = read_csv(input_dir / "pep_county_timeseries.csv")
    tract_df = read_csv(input_dir / "acs_tract_profile.csv")
    pl_county = read_csv(input_dir / "decennial_pl_county.csv")
    vtd_df = read_csv(input_dir / "decennial_pl_vtd.csv")
    cbp_df = read_csv(input_dir / "cbp_county_naics.csv")

    outputs: List[Path] = []
    if not acs_ts.empty:
        outputs.append(plot_population_income_trends(acs_ts, pep_ts, output_dir, formats))
    if not tract_df.empty:
        outputs.append(plot_tract_income_distribution(tract_df, output_dir, formats))
        outputs.append(plot_income_vs_poverty_scatter(tract_df, output_dir, formats))
        outputs.append(plot_tract_correlation_heatmap(tract_df, output_dir, formats))
    if not pl_county.empty:
        outputs.append(plot_county_race_composition(pl_county, output_dir, formats))
    if not cbp_df.empty:
        outputs.append(plot_cbp_top_industries(cbp_df, output_dir, formats))
    if not vtd_df.empty:
        outputs.append(plot_vtd_population_rank(vtd_df, output_dir, formats))
    if not acs_ts.empty and (not pep_ts.empty or not pl_county.empty):
        outputs.append(plot_population_source_comparison(acs_ts, pep_ts, pl_county, output_dir, formats))
    if not acs_ts.empty and not pep_ts.empty:
        outputs.append(plot_population_growth_rates(acs_ts, pep_ts, output_dir, formats))
    if not tract_df.empty and {"NAME", "median_household_income", "poverty_rate_pct"}.issubset(tract_df.columns):
        outputs.append(plot_tract_extremes(tract_df, output_dir, formats))
    if not tract_df.empty and {"median_household_income", "total_population", "poverty_rate_pct"}.issubset(tract_df.columns):
        outputs.append(plot_tract_population_income_bubble(tract_df, output_dir, formats))

    if not outputs:
        logger.warning("No figures generated. Ensure pipeline outputs exist in %s", input_dir)
        return

    logger.info("Generated %d figure sets (%s):", len(outputs), ", ".join(formats))
    for path in outputs:
        logger.info("  - %s", path)


if __name__ == "__main__":
    main()
