"""Exploratory data analysis, statistics, and visualization package."""

from src.analysis.eda import EDAEngine
from src.analysis.statistics import (
    compute_correlation_analysis,
    compute_descriptive_statistics,
    compute_duplicate_analysis,
    compute_missing_analysis,
    compute_outlier_analysis,
    compute_target_analysis,
    compute_timeseries_trend_analysis,
    compute_unique_analysis,
)
from src.analysis.visualization import generate_eda_plots

__all__ = [
    "EDAEngine",
    "compute_correlation_analysis",
    "compute_descriptive_statistics",
    "compute_duplicate_analysis",
    "compute_missing_analysis",
    "compute_outlier_analysis",
    "compute_target_analysis",
    "compute_timeseries_trend_analysis",
    "compute_unique_analysis",
    "generate_eda_plots",
]
