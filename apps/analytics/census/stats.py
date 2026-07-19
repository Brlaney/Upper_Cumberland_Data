#!/usr/bin/env python3
"""
Statistical analysis for Putnam County Census outputs.

Usage:
    python -m apps.analytics.census.stats
    python -m apps.analytics.census.stats --input-dir data-output/analytics/census/processed
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from matplotlib.ticker import StrMethodFormatter


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_style() -> None:
    sns.set_theme(style="ticks", context="talk", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Serif",
            "svg.fonttype": "none",
        }
    )


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def save_plot(fig: plt.Figure, output_path: Path, formats: List[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = output_path.with_suffix("")
    fig.tight_layout(pad=2.0)
    for fmt in formats:
        fig.savefig(base.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)


def parse_formats(raw: str) -> List[str]:
    allowed = {"png", "svg", "pdf"}
    formats = [item.strip().lower().lstrip(".") for item in raw.split(",") if item.strip()]
    if not formats:
        return ["png", "svg"]
    bad = [fmt for fmt in formats if fmt not in allowed]
    if bad:
        raise ValueError(f"Unsupported format(s): {bad}. Allowed: {sorted(allowed)}")
    return list(dict.fromkeys(formats))


def save_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def pretty_metric(metric: str) -> str:
    label_map = {
        "total_population": "Total population",
        "median_household_income": "Median household income (USD)",
        "poverty_rate_pct": "Poverty rate (%)",
        "median_home_value": "Median home value (USD)",
        "median_gross_rent": "Median gross rent (USD)",
        "unemployment_rate_pct": "Unemployment rate (%)",
        "hispanic_count": "Hispanic count",
    }
    return label_map.get(metric, metric)


def gini(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    if np.all(arr == 0):
        return 0.0
    if np.any(arr < 0):
        arr = arr - arr.min()
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1) / n)


def descriptive_stats(df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    out = df[metrics].describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).T
    out["iqr"] = out["75%"] - out["25%"]
    out["cv"] = out["std"] / out["mean"]
    out = out.reset_index().rename(columns={"index": "metric"})
    return out


def correlation_with_pvalues(
    df: pd.DataFrame, metrics: List[str], method: str = "pearson"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    corr = pd.DataFrame(index=metrics, columns=metrics, dtype=float)
    pvals = pd.DataFrame(index=metrics, columns=metrics, dtype=float)
    for m1 in metrics:
        for m2 in metrics:
            if m1 == m2:
                corr.loc[m1, m2] = 1.0
                pvals.loc[m1, m2] = 0.0
                continue
            pair = df[[m1, m2]].dropna()
            if len(pair) < 3:
                corr.loc[m1, m2] = np.nan
                pvals.loc[m1, m2] = np.nan
                continue
            if method == "spearman":
                r, p = stats.spearmanr(pair[m1], pair[m2])
            else:
                r, p = stats.pearsonr(pair[m1], pair[m2])
            corr.loc[m1, m2] = r
            pvals.loc[m1, m2] = p
    return corr, pvals


def run_regressions(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    models = [
        ("median_household_income", "poverty_rate_pct"),
        ("median_household_income", "median_home_value"),
        ("poverty_rate_pct", "unemployment_rate_pct"),
    ]
    rows: List[Dict[str, float]] = []
    residuals: Dict[str, pd.DataFrame] = {}

    for x_col, y_col in models:
        if x_col not in df.columns or y_col not in df.columns:
            continue
        work = df[[x_col, y_col]].dropna()
        if len(work) < 3:
            continue
        result = stats.linregress(work[x_col], work[y_col])
        y_pred = result.intercept + result.slope * work[x_col]
        resid = work[y_col] - y_pred

        model_name = f"{y_col}~{x_col}"
        residuals[model_name] = pd.DataFrame(
            {
                "x": work[x_col].values,
                "y": work[y_col].values,
                "y_pred": y_pred.values,
                "residual": resid.values,
            }
        )
        rows.append(
            {
                "model": model_name,
                "n": len(work),
                "slope": result.slope,
                "intercept": result.intercept,
                "r": result.rvalue,
                "r_squared": result.rvalue ** 2,
                "p_value": result.pvalue,
                "std_err": result.stderr,
            }
        )

    return pd.DataFrame(rows), residuals


def detect_outliers(df: pd.DataFrame, metrics: List[str], z_threshold: float = 2.0) -> pd.DataFrame:
    work = df[metrics].apply(pd.to_numeric, errors="coerce")
    z = pd.DataFrame(stats.zscore(work, nan_policy="omit"), columns=work.columns, index=work.index)
    mask = z.abs() > z_threshold

    outlier_rows: List[Dict[str, object]] = []
    for idx in mask.index[mask.any(axis=1)]:
        flagged = [col for col in metrics if bool(mask.loc[idx, col])]
        outlier_rows.append(
            {
                "row_index": int(idx),
                "tract": df.loc[idx, "tract"] if "tract" in df.columns else None,
                "tract_geoid": df.loc[idx, "tract_geoid"] if "tract_geoid" in df.columns else None,
                "name": df.loc[idx, "NAME"] if "NAME" in df.columns else None,
                "flagged_metrics": ", ".join(flagged),
            }
        )
    return pd.DataFrame(outlier_rows)


def plot_qq(values: pd.Series, title: str, output_path: Path, formats: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    stats.probplot(values.dropna(), dist="norm", plot=ax)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    save_plot(fig, output_path, formats)


def plot_bootstrap_mean_distribution(
    values: pd.Series, title: str, output_path: Path, formats: List[str]
) -> Dict[str, float]:
    arr = values.dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    n_boot = 5000
    boot_means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    lower, upper = np.percentile(boot_means, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(boot_means, bins=45, kde=True, color="#4c78a8", ax=ax)
    ax.axvline(lower, color="#d62728", linestyle="--", linewidth=2, label="95% CI lower")
    ax.axvline(upper, color="#d62728", linestyle="--", linewidth=2, label="95% CI upper")
    ax.axvline(arr.mean(), color="#2ca02c", linewidth=2, label="Observed mean")
    ax.set_title(title)
    ax.set_xlabel("Bootstrap mean")
    ax.set_ylabel("Frequency")
    ax.legend()
    save_plot(fig, output_path, formats)

    return {"observed_mean": float(arr.mean()), "ci_95_lower": float(lower), "ci_95_upper": float(upper)}


def plot_regression_residuals(residuals: Dict[str, pd.DataFrame], output_path: Path, formats: List[str]) -> None:
    if not residuals:
        return

    n = len(residuals)
    fig, axes = plt.subplots(n, 1, figsize=(12, 4.6 * n), squeeze=False)
    axes_flat = axes[:, 0]

    for ax, (name, frame) in zip(axes_flat, residuals.items()):
        sns.scatterplot(x=frame["y_pred"], y=frame["residual"], s=75, alpha=0.85, ax=ax)
        x_vals = frame["y_pred"].to_numpy(dtype=float)
        y_vals = frame["residual"].to_numpy(dtype=float)
        if len(x_vals) >= 2 and np.nanstd(x_vals) > 0:
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            x_line = np.linspace(np.nanmin(x_vals), np.nanmax(x_vals), 150)
            y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, color="#d62728", linewidth=2.0, alpha=0.85)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"Residuals vs Fitted: {name}", pad=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual")
        ax.grid(True, alpha=0.3)
        if np.nanmax(np.abs(frame["y_pred"])) >= 1000:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if np.nanmax(np.abs(frame["residual"])) >= 1000:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    save_plot(fig, output_path, formats)


def plot_metric_violin(df: pd.DataFrame, metrics: List[str], output_path: Path, formats: List[str]) -> None:
    if not metrics:
        return

    label_map = {
        "total_population": "Total population",
        "median_household_income": "Median household income (USD)",
        "poverty_rate_pct": "Poverty rate (%)",
        "median_home_value": "Median home value (USD)",
        "median_gross_rent": "Median gross rent (USD)",
        "unemployment_rate_pct": "Unemployment rate (%)",
        "hispanic_count": "Hispanic count",
    }

    n = len(metrics)
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.5 * rows))
    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for ax, metric in zip(axes_flat, metrics):
        series = pd.to_numeric(df[metric], errors="coerce").dropna()
        sns.violinplot(x=series, inner="quartile", cut=0, color="#72b7b2", ax=ax)
        sns.stripplot(x=series, color="black", size=3, alpha=0.45, jitter=0.08, ax=ax)
        ax.set_title(label_map.get(metric, metric), pad=10)
        ax.set_xlabel("")
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.grid(True, axis="x", alpha=0.25)

        if metric.endswith("_pct"):
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        else:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Distribution of Key Tract-Level Metrics (Metric-Specific Scales)", y=1.01, fontsize=16)
    save_plot(fig, output_path, formats)


def plot_correlation_significance(
    corr: pd.DataFrame,
    pvals: pd.DataFrame,
    output_path: Path,
    formats: List[str],
) -> None:
    if corr.empty:
        return

    corr_work = corr.copy()
    corr_work.index = [pretty_metric(x) for x in corr_work.index]
    corr_work.columns = [pretty_metric(x) for x in corr_work.columns]
    p_work = pvals.copy()
    p_work.index = [pretty_metric(x) for x in p_work.index]
    p_work.columns = [pretty_metric(x) for x in p_work.columns]

    annot = pd.DataFrame("", index=corr_work.index, columns=corr_work.columns, dtype=object)
    for idx in corr_work.index:
        for col in corr_work.columns:
            r = corr_work.loc[idx, col]
            p = p_work.loc[idx, col]
            if pd.isna(r):
                annot.loc[idx, col] = ""
                continue
            stars = ""
            if p < 0.001:
                stars = "***"
            elif p < 0.01:
                stars = "**"
            elif p < 0.05:
                stars = "*"
            annot.loc[idx, col] = f"{r:.2f}{stars}"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_work,
        cmap="vlag",
        center=0,
        vmin=-1.0,
        vmax=1.0,
        annot=annot.values,
        fmt="",
        linewidths=0.8,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix with Significance Markers (* p<0.05, ** p<0.01, *** p<0.001)", pad=14)
    ax.tick_params(axis="x", rotation=35, labelsize=10)
    ax.tick_params(axis="y", rotation=0, labelsize=10)
    save_plot(fig, output_path, formats)


def plot_regression_fit_panels(residuals: Dict[str, pd.DataFrame], output_path: Path, formats: List[str]) -> None:
    if not residuals:
        return

    n = len(residuals)
    fig, axes = plt.subplots(n, 1, figsize=(12, 5.2 * n), squeeze=False)
    axes_flat = axes[:, 0]

    for ax, (model_name, frame) in zip(axes_flat, residuals.items()):
        x_col = model_name.split("~", 1)[1] if "~" in model_name else "x"
        y_col = model_name.split("~", 1)[0] if "~" in model_name else "y"

        x_vals = frame["x"].to_numpy(dtype=float)
        y_vals = frame["y"].to_numpy(dtype=float)
        y_pred = frame["y_pred"].to_numpy(dtype=float)
        order = np.argsort(x_vals)

        ax.scatter(x_vals, y_vals, s=70, alpha=0.85, color="#1f77b4", edgecolor="white", linewidth=0.6)
        ax.plot(x_vals[order], y_pred[order], color="#d62728", linewidth=2.2, label="OLS fit")

        r = np.corrcoef(y_vals, y_pred)[0, 1] if len(y_vals) >= 2 else np.nan
        r2 = r * r if np.isfinite(r) else np.nan
        ax.set_title(f"Regression Fit: {pretty_metric(y_col)} ~ {pretty_metric(x_col)}", pad=12)
        ax.set_xlabel(pretty_metric(x_col))
        ax.set_ylabel(pretty_metric(y_col))
        if np.nanmax(np.abs(x_vals)) >= 1000:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if np.nanmax(np.abs(y_vals)) >= 1000:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        if np.isfinite(r2):
            ax.text(
                0.02,
                0.98,
                f"$R^2$ = {r2:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "gray"},
                fontsize=10,
            )

    save_plot(fig, output_path, formats)


def plot_outlier_metric_counts(outliers: pd.DataFrame, output_path: Path, formats: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    if outliers.empty or "flagged_metrics" not in outliers.columns:
        ax.text(0.5, 0.5, "No outliers flagged at z > 2.0.", ha="center", va="center")
        ax.set_axis_off()
        save_plot(fig, output_path, formats)
        return

    exploded = outliers["flagged_metrics"].astype(str).str.split(",").explode().str.strip()
    exploded = exploded[exploded != ""]
    counts = exploded.value_counts().sort_values(ascending=True)
    if counts.empty:
        ax.text(0.5, 0.5, "No outliers flagged at z > 2.0.", ha="center", va="center")
        ax.set_axis_off()
        save_plot(fig, output_path, formats)
        return

    labels = [pretty_metric(item) for item in counts.index]
    ax.barh(labels, counts.values, color=sns.color_palette("rocket", len(counts)))
    ax.set_title("Outlier Flags by Metric (Tracts with |z| > 2)")
    ax.set_xlabel("Number of flagged tracts")
    ax.set_ylabel("Metric")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    save_plot(fig, output_path, formats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical analysis for Putnam Census outputs.")
    parser.add_argument("--input-dir", default="data-output/analytics/census/processed", help="Input CSV directory")
    parser.add_argument("--analysis-dir", default="data-output/analytics/census/analysis", help="Analysis output directory")
    parser.add_argument("--plots-dir", default="data-output/analytics/census/graphs/stats", help="Stat plot output directory")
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
    analysis_dir = Path(args.analysis_dir)
    plots_dir = Path(args.plots_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    tract_df = read_csv(input_dir / "acs_tract_profile.csv")
    if tract_df.empty:
        logger.error("Missing or empty tract dataset: %s", input_dir / "acs_tract_profile.csv")
        return

    metrics_candidate = [
        "total_population",
        "median_household_income",
        "poverty_rate_pct",
        "median_home_value",
        "median_gross_rent",
        "unemployment_rate_pct",
        "hispanic_count",
    ]
    metrics = [m for m in metrics_candidate if m in tract_df.columns]
    tract_numeric = tract_df.copy()
    for col in metrics:
        tract_numeric[col] = pd.to_numeric(tract_numeric[col], errors="coerce")

    desc = descriptive_stats(tract_numeric, metrics)
    desc.to_csv(analysis_dir / "tract_descriptive_stats.csv", index=False)

    pearson_corr, pearson_p = correlation_with_pvalues(tract_numeric, metrics, method="pearson")
    pearson_corr.to_csv(analysis_dir / "tract_correlations_pearson.csv")
    pearson_p.to_csv(analysis_dir / "tract_correlations_pearson_pvalues.csv")
    plot_correlation_significance(
        pearson_corr,
        pearson_p,
        plots_dir / "stats_correlation_significance.png",
        formats,
    )

    spearman_corr, spearman_p = correlation_with_pvalues(tract_numeric, metrics, method="spearman")
    spearman_corr.to_csv(analysis_dir / "tract_correlations_spearman.csv")
    spearman_p.to_csv(analysis_dir / "tract_correlations_spearman_pvalues.csv")

    regression_df, residual_frames = run_regressions(tract_numeric)
    regression_df.to_csv(analysis_dir / "regression_results.csv", index=False)
    plot_regression_fit_panels(residual_frames, plots_dir / "stats_regression_fit_panels.png", formats)

    outliers = detect_outliers(tract_numeric, metrics, z_threshold=2.0)
    outliers.to_csv(analysis_dir / "tract_outliers_zscore.csv", index=False)
    plot_outlier_metric_counts(outliers, plots_dir / "stats_outlier_metric_counts.png", formats)

    income_values = tract_numeric["median_household_income"] if "median_household_income" in tract_numeric else pd.Series(dtype=float)
    summary_payload: Dict[str, object] = {
        "n_tracts": int(len(tract_numeric)),
        "metrics_used": metrics,
        "gini_median_household_income": gini(income_values),
        "gini_median_home_value": gini(tract_numeric["median_home_value"]) if "median_home_value" in tract_numeric else float("nan"),
        "outlier_count_z_gt_2": int(len(outliers)),
    }

    if not income_values.dropna().empty:
        plot_qq(
            income_values,
            "Q-Q Plot: Tract Median Household Income",
            plots_dir / "stats_qq_income.png",
            formats,
        )
        bootstrap_summary = plot_bootstrap_mean_distribution(
            income_values,
            "Bootstrap Distribution of Mean Tract Median Household Income",
            plots_dir / "stats_bootstrap_income_mean.png",
            formats,
        )
        summary_payload["income_bootstrap"] = bootstrap_summary

    plot_regression_residuals(residual_frames, plots_dir / "stats_regression_residuals.png", formats)
    plot_metric_violin(tract_numeric, metrics, plots_dir / "stats_metric_violin.png", formats)

    save_json(summary_payload, analysis_dir / "statistical_summary.json")
    logger.info("Statistical analysis outputs written to %s", analysis_dir)
    logger.info("Statistical plots written to %s", plots_dir)


if __name__ == "__main__":
    main()
