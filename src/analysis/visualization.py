"""Visualization generators for automated EDA reports (Matplotlib, Seaborn, Plotly)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from src.utils.logging_config import get_logger

logger = get_logger("analysis.visualization")

sns.set_theme(style="whitegrid", context="notebook")


def generate_eda_plots(
    df: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
    sensor_cols: list[str],
    target_cols: list[str],
    entity_col: str | None = None,
    time_col: str | None = None,
    max_sensors_per_grid: int = 12,
) -> list[str]:
    """Generate and save EDA charts in PNG (and interactive Plotly HTML where useful)."""
    plot_dir = output_dir / dataset_name
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    numeric_sensors = [
        c for c in sensor_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 1
    ]
    if not numeric_sensors:
        numeric_sensors = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in target_cols and c != entity_col and df[c].nunique(dropna=True) > 1
        ]

    selected_sensors = numeric_sensors[:max_sensors_per_grid]

    if selected_sensors:
        saved_files.append(str(_plot_histograms(df, selected_sensors, dataset_name, plot_dir)))
        saved_files.append(str(_plot_boxplots(df, selected_sensors, dataset_name, plot_dir)))
        saved_files.append(str(_plot_correlation_heatmap(df, numeric_sensors[:22], dataset_name, plot_dir)))

        pair_path = _plot_pairplot(df, selected_sensors[:5], target_cols, dataset_name, plot_dir)
        if pair_path:
            saved_files.append(str(pair_path))

    target_path = _plot_target_distribution(df, target_cols, dataset_name, plot_dir)
    if target_path:
        saved_files.append(str(target_path))

    if time_col and time_col in df.columns and selected_sensors:
        trend_png = _plot_sensor_trends(df, selected_sensors[:6], entity_col, time_col, dataset_name, plot_dir)
        if trend_png:
            saved_files.append(str(trend_png))
        trend_html = _plot_interactive_trends_plotly(df, selected_sensors[:6], entity_col, time_col, dataset_name, plot_dir)
        if trend_html:
            saved_files.append(str(trend_html))

    logger.info("Generated %d EDA visual artifacts for '%s' in %s", len(saved_files), dataset_name, plot_dir)
    return saved_files


def _plot_histograms(
    df: pd.DataFrame,
    cols: list[str],
    dataset_name: str,
    plot_dir: Path,
) -> Path:
    n_cols = min(3, len(cols))
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(cols):
        ax = axes_arr[idx]
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        sns.histplot(series, kde=True, bins=30, ax=ax, color="#1f77b4")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")

    for idx in range(len(cols), len(axes_arr)):
        axes_arr[idx].set_visible(False)

    fig.suptitle(f"{dataset_name.upper()} - Sensor Distributions", fontsize=13, y=1.01)
    fig.tight_layout()
    out = plot_dir / "sensor_distributions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_boxplots(
    df: pd.DataFrame,
    cols: list[str],
    dataset_name: str,
    plot_dir: Path,
) -> Path:
    n_cols = min(3, len(cols))
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.2 * n_rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(cols):
        ax = axes_arr[idx]
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        sns.boxplot(x=series, ax=ax, color="#2ca02c")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")

    for idx in range(len(cols), len(axes_arr)):
        axes_arr[idx].set_visible(False)

    fig.suptitle(f"{dataset_name.upper()} - Sensor Box Plots (Outlier Inspection)", fontsize=13, y=1.01)
    fig.tight_layout()
    out = plot_dir / "sensor_boxplots.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_correlation_heatmap(
    df: pd.DataFrame,
    cols: list[str],
    dataset_name: str,
    plot_dir: Path,
) -> Path:
    corr = df[cols].corr()
    size = max(7.0, min(14.0, len(cols) * 0.6))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        annot=len(cols) <= 10,
        fmt=".2f",
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title(f"{dataset_name.upper()} - Sensor Correlation Heatmap", fontsize=12)
    fig.tight_layout()
    out = plot_dir / "correlation_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_target_distribution(
    df: pd.DataFrame,
    target_cols: list[str],
    dataset_name: str,
    plot_dir: Path,
) -> Path | None:
    present = [c for c in target_cols if c in df.columns]
    if not present:
        return None

    primary_target = present[0]
    series = df[primary_target].dropna()
    if series.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.2))
    if series.nunique() <= 20:
        counts = series.value_counts().sort_index()
        sns.barplot(x=[str(k) for k in counts.index], y=counts.values, ax=ax, color="#d62728")
        ax.set_ylabel("Count")
        ax.set_xlabel(primary_target)
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                        ha="center", va="bottom", fontsize=9)
    else:
        sns.histplot(series, kde=True, bins=35, ax=ax, color="#9467bd")
        ax.set_xlabel(primary_target)
        ax.set_ylabel("Frequency")

    ax.set_title(f"{dataset_name.upper()} - Target Distribution ({primary_target})")
    fig.tight_layout()
    out = plot_dir / "target_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_sensor_trends(
    df: pd.DataFrame,
    cols: list[str],
    entity_col: str | None,
    time_col: str,
    dataset_name: str,
    plot_dir: Path,
) -> Path | None:
    if not cols:
        return None

    sample_entities = []
    if entity_col and entity_col in df.columns:
        sample_entities = list(df[entity_col].dropna().unique()[:4])

    n_cols = min(2, len(cols))
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 3.3 * n_rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(cols):
        ax = axes_arr[idx]
        if sample_entities and entity_col:
            sub = df[df[entity_col].isin(sample_entities)].sort_values([entity_col, time_col])
            for ent in sample_entities:
                ent_df = sub[sub[entity_col] == ent]
                ax.plot(ent_df[time_col], ent_df[col], alpha=0.85, linewidth=1.2, label=f"{entity_col}={ent}")
            if idx == 0:
                ax.legend(fontsize=8, loc="best")
        else:
            sub = df.sort_values(time_col).iloc[:2000]
            ax.plot(sub[time_col], sub[col], linewidth=1.0, color="#1f77b4")
        ax.set_title(f"{col} over {time_col}", fontsize=10)
        ax.set_xlabel(time_col)

    for idx in range(len(cols), len(axes_arr)):
        axes_arr[idx].set_visible(False)

    fig.suptitle(f"{dataset_name.upper()} - Sensor Degradation / Time Trends", fontsize=13, y=1.01)
    fig.tight_layout()
    out = plot_dir / "sensor_trends.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_interactive_trends_plotly(
    df: pd.DataFrame,
    cols: list[str],
    entity_col: str | None,
    time_col: str,
    dataset_name: str,
    plot_dir: Path,
) -> Path | None:
    if not cols:
        return None
    target_sensor = cols[0]
    plot_df = df.copy()
    if entity_col and entity_col in plot_df.columns:
        sample_entities = list(plot_df[entity_col].dropna().unique()[:5])
        plot_df = plot_df[plot_df[entity_col].isin(sample_entities)].sort_values([entity_col, time_col])
        fig = px.line(
            plot_df,
            x=time_col,
            y=target_sensor,
            color=plot_df[entity_col].astype(str),
            title=f"{dataset_name.upper()} - Interactive Trend ({target_sensor} vs {time_col})",
        )
    else:
        plot_df = plot_df.sort_values(time_col).iloc[:2000]
        fig = px.line(
            plot_df,
            x=time_col,
            y=target_sensor,
            title=f"{dataset_name.upper()} - Interactive Trend ({target_sensor} vs {time_col})",
        )
    out = plot_dir / "interactive_sensor_trend.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out


def _plot_pairplot(
    df: pd.DataFrame,
    cols: list[str],
    target_cols: list[str],
    dataset_name: str,
    plot_dir: Path,
) -> Path | None:
    if len(cols) < 2:
        return None
    sample_df = df.sample(n=min(len(df), 1000), random_state=42)
    hue_col = None
    for t in target_cols:
        if t in sample_df.columns and sample_df[t].nunique() <= 5:
            hue_col = t
            break

    use_cols = cols + ([hue_col] if hue_col else [])
    grid = sns.pairplot(sample_df[use_cols].dropna(), hue=hue_col, corner=True, plot_kws={"alpha": 0.5, "s": 16})
    grid.fig.suptitle(f"{dataset_name.upper()} - Pairwise Sensor Relationships (Sampled)", y=1.02)
    out = plot_dir / "pairwise_relationships.png"
    grid.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(grid.fig)
    return out
