"""Tests for Automated EDA and Data Quality Intelligence checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.eda import EDAEngine
from src.data.dataset_registry import DatasetRegistry
from src.validation.data_quality import DataQualityEngine


def test_eda_engine_generates_json_markdown_and_plots(populated_registry: DatasetRegistry) -> None:
    engine = EDAEngine(paths=populated_registry.paths, registry=populated_registry)
    summary = engine.run("ai4i", generate_plots=True)

    assert summary["dimensions"] == {"rows": 60, "columns": 14}
    assert Path(summary["json_report_path"]).exists()
    assert Path(summary["markdown_report_path"]).exists()
    assert len(summary["plot_files"]) >= 4
    for p in summary["plot_files"]:
        assert Path(p).exists()

    ts_summary = engine.run("cmapss", generate_plots=True)
    assert ts_summary["timeseries_analysis"]["applicable"] is True
    assert ts_summary["timeseries_analysis"]["num_entities"] == 6


def test_data_quality_detects_all_injected_defects(
    populated_registry: DatasetRegistry,
    synthetic_ai4i_df: pd.DataFrame,
    synthetic_cmapss_df: pd.DataFrame,
) -> None:
    engine = DataQualityEngine(paths=populated_registry.paths, registry=populated_registry)

    # Inject missing values, duplicates, infinities, out-of-range value, unexpected category
    corrupted_ai4i = synthetic_ai4i_df.copy()
    corrupted_ai4i.loc[0, "Torque [Nm]"] = np.nan
    corrupted_ai4i.loc[1, "Air temperature [K]"] = np.inf
    corrupted_ai4i.loc[2, "Torque [Nm]"] = 999.0  # Out of range [0, 150]
    corrupted_ai4i.loc[3, "Type"] = "Z_UNKNOWN"
    corrupted_ai4i = pd.concat([corrupted_ai4i, corrupted_ai4i.iloc[[4]]], ignore_index=True)

    # Pass a overlapping reference DataFrame to trigger contamination check
    ref_df = corrupted_ai4i.iloc[[5, 6]].copy()
    report = engine.validate("ai4i", df=corrupted_ai4i, reference_df=ref_df)

    checks = report["checks"]
    assert checks["missing_values"]["total_missing_cells"] == 1
    assert checks["duplicates"]["duplicate_rows"] == 1
    assert checks["infinite_values"]["total_infinite_values"] == 1
    assert checks["physical_range_violations"]["total_range_violations"] >= 1
    assert checks["unexpected_categories"]["total_unexpected_categories"] == 1
    assert checks["data_leakage_and_contamination"]["leakage_risk_detected"] is True
    assert checks["data_leakage_and_contamination"]["train_test_contamination"]["exact_row_overlap"] >= 2
    assert "NOT a scientifically validated machine-health score" in report["score_methodology_note"]
    assert 0.0 <= report["heuristic_data_quality_score"] < 100.0
    assert Path(report["json_report_path"]).exists()
    assert Path(report["markdown_report_path"]).exists()

    # Inject non-monotonic & irregular timestamps in C-MAPSS
    bad_ts = synthetic_cmapss_df.copy()
    idx_u1 = bad_ts.index[bad_ts["unit_id"] == 1].tolist()
    bad_ts.loc[idx_u1[5], "time_cycles"] = 1  # Non-monotonic drop
    bad_ts.loc[idx_u1[10], "time_cycles"] = 99  # Irregular jump

    ts_report = engine.validate("cmapss", df=bad_ts)
    ts_checks = ts_report["checks"]["timestamp_integrity"]
    assert ts_checks["applicable"] is True
    assert ts_checks["non_monotonic_group_count"] >= 1
    assert ts_checks["irregular_step_group_count"] >= 1
    assert ts_report["checks"]["constant_columns"]["count"] >= 6
