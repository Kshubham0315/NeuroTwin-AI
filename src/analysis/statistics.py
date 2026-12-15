"""Statistical analysis helpers for automated exploratory data analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_descriptive_statistics(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, dict[str, Any]]:
    """Compute descriptive statistics for numeric columns."""
    stats: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            stats[col] = {"count": 0}
            continue
        q = series.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        stats[col] = {
            "count": int(series.shape[0]),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if series.shape[0] > 1 else 0.0,
            "min": float(series.min()),
            "p05": float(q.loc[0.05]),
            "q25": float(q.loc[0.25]),
            "median": float(q.loc[0.5]),
            "q75": float(q.loc[0.75]),
            "p95": float(q.loc[0.95]),
            "max": float(series.max()),
            "skewness": float(series.skew()) if series.shape[0] > 2 else 0.0,
            "kurtosis": float(series.kurtosis()) if series.shape[0] > 3 else 0.0,
            "zero_fraction": float((series == 0).mean()),
        }
    return stats


def compute_missing_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze missing values per column and overall."""
    total_rows = max(len(df), 1)
    per_column: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        per_column[str(col)] = {
            "missing_count": missing_count,
            "missing_pct": round(float(missing_count / total_rows * 100.0), 4),
        }
    total_cells = df.shape[0] * max(df.shape[1], 1)
    total_missing = int(df.isna().sum().sum())
    return {
        "total_missing_cells": total_missing,
        "total_missing_pct": round(float(total_missing / max(total_cells, 1) * 100.0), 4),
        "columns_with_missing": [c for c, v in per_column.items() if v["missing_count"] > 0],
        "per_column": per_column,
    }


def compute_duplicate_analysis(df: pd.DataFrame, id_column: str | None = None) -> dict[str, Any]:
    """Analyze exact duplicate rows and duplicate entity IDs if applicable."""
    exact_dups = int(df.duplicated().sum())
    result: dict[str, Any] = {
        "exact_duplicate_rows": exact_dups,
        "exact_duplicate_pct": round(float(exact_dups / max(len(df), 1) * 100.0), 4),
    }
    if id_column and id_column in df.columns:
        unique_ids = int(df[id_column].nunique(dropna=True))
        result["id_column"] = id_column
        result["unique_entity_ids"] = unique_ids
    return result


def compute_unique_analysis(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute unique counts and cardinality ratios for every column."""
    n_rows = max(len(df), 1)
    out: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        nunique = int(df[col].nunique(dropna=True))
        out[str(col)] = {
            "unique_count": nunique,
            "unique_ratio": round(float(nunique / n_rows), 6),
            "is_constant": nunique <= 1,
        }
    return out


def compute_outlier_analysis(
    df: pd.DataFrame,
    numeric_cols: list[str],
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """Detect statistical outliers using IQR fences and Z-scores (non-destructive)."""
    results: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            results[col] = {"iqr_outliers": 0, "iqr_outlier_pct": 0.0, "zscore_outliers": 0}
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        iqr_count = int(((series < lower) | (series > upper)).sum()) if iqr > 0 else 0

        std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
        if std > 0:
            z = np.abs((series - float(series.mean())) / std)
            z_count = int((z > zscore_threshold).sum())
        else:
            z_count = 0

        results[col] = {
            "iqr_lower_fence": lower,
            "iqr_upper_fence": upper,
            "iqr_outliers": iqr_count,
            "iqr_outlier_pct": round(float(iqr_count / len(series) * 100.0), 4),
            "zscore_outliers": z_count,
            "zscore_outlier_pct": round(float(z_count / len(series) * 100.0), 4),
        }
    return results


def compute_target_analysis(df: pd.DataFrame, target_cols: list[str]) -> dict[str, Any]:
    """Analyze classification label distributions or continuous target distributions."""
    analysis: dict[str, Any] = {}
    for col in target_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        nunique = int(series.nunique())
        if nunique <= 20:
            counts = series.value_counts().to_dict()
            pcts = (series.value_counts(normalize=True) * 100.0).round(4).to_dict()
            min_count = min(counts.values()) if counts else 1
            max_count = max(counts.values()) if counts else 1
            analysis[col] = {
                "kind": "categorical_or_binary",
                "value_counts": {str(k): int(v) for k, v in counts.items()},
                "percentages": {str(k): float(v) for k, v in pcts.items()},
                "imbalance_ratio": round(float(max_count / max(min_count, 1)), 4),
            }
        else:
            analysis[col] = {
                "kind": "continuous",
                "mean": float(series.mean()),
                "std": float(series.std(ddof=1)),
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
            }
    return analysis


def compute_correlation_analysis(
    df: pd.DataFrame,
    numeric_cols: list[str],
    top_k: int = 15,
) -> dict[str, Any]:
    """Compute Pearson correlation matrix and top correlated column pairs."""
    valid_cols = [c for c in numeric_cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return {"columns": valid_cols, "matrix": {}, "top_pairs": []}

    corr = df[valid_cols].corr(method="pearson").fillna(0.0)
    pairs: list[dict[str, Any]] = []
    for i, c1 in enumerate(valid_cols):
        for j in range(i + 1, len(valid_cols)):
            c2 = valid_cols[j]
            val = float(corr.loc[c1, c2])
            pairs.append({"feature_1": c1, "feature_2": c2, "pearson_r": round(val, 4), "abs_r": abs(val)})

    pairs.sort(key=lambda item: item["abs_r"], reverse=True)
    return {
        "columns": valid_cols,
        "matrix": {str(k): {str(ik): round(float(iv), 4) for ik, iv in v.items()} for k, v in corr.to_dict().items()},
        "top_pairs": [{k: v for k, v in p.items() if k != "abs_r"} for p in pairs[:top_k]],
    }


def compute_timeseries_trend_analysis(
    df: pd.DataFrame,
    entity_col: str | None,
    time_col: str | None,
    sensor_cols: list[str],
) -> dict[str, Any]:
    """Analyze run lengths, temporal coverage, and sensor degradation slopes."""
    if not time_col or time_col not in df.columns:
        return {"applicable": False}

    result: dict[str, Any] = {
        "applicable": True,
        "time_column": time_col,
        "entity_column": entity_col,
        "time_min": float(pd.to_numeric(df[time_col], errors="coerce").min()),
        "time_max": float(pd.to_numeric(df[time_col], errors="coerce").max()),
    }

    if entity_col and entity_col in df.columns:
        lengths = df.groupby(entity_col)[time_col].count()
        result["num_entities"] = int(lengths.shape[0])
        result["trajectory_length_stats"] = {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "mean": round(float(lengths.mean()), 2),
            "max": int(lengths.max()),
        }

    # Estimate linear degradation slope over normalized lifecycle or time
    sensor_trends: dict[str, dict[str, Any]] = {}
    for col in sensor_cols:
        if col not in df.columns:
            continue
        sub = df[[time_col, col]].dropna()
        if len(sub) < 5 or sub[col].nunique() <= 1:
            continue
        corr = float(sub[time_col].corr(sub[col]))
        if np.isnan(corr):
            corr = 0.0
        sensor_trends[col] = {
            "time_correlation": round(corr, 4),
            "direction": "increasing" if corr > 0.1 else ("decreasing" if corr < -0.1 else "stable_or_nonlinear"),
        }
    result["sensor_trends"] = sensor_trends
    return result
