"""LangChain/LangGraph tools for the NeuroTwin-AI Data Intelligence Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_core.tools import BaseTool, tool

from agents.data_intelligence.schemas import (
    DatasetNameInput,
    FeatureGenerationInput,
    PreprocessDatasetInput,
    ToolExecutionResult,
)
from src.analysis.eda import EDAEngine
from src.analysis.statistics import compute_outlier_analysis
from src.data.dataset_registry import DatasetRegistry
from src.features.feature_pipeline import FeatureEngineeringPipeline
from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import PathConfig
from src.utils.logging_config import get_logger
from src.validation.data_quality import DataQualityEngine

logger = get_logger("agent.tools")


class DataIntelligenceToolkit:
    """Factory binding all 9 Phase 1 Data Intelligence tools to a configurable PathConfig."""

    def __init__(self, paths: PathConfig | None = None, require_explicit_approval: bool = False) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.registry = DatasetRegistry(self.paths)
        self.eda_engine = EDAEngine(self.paths, self.registry)
        self.quality_engine = DataQualityEngine(self.paths, self.registry)
        self.preprocessing_pipeline = PreprocessingPipeline(self.paths, self.registry)
        self.feature_pipeline = FeatureEngineeringPipeline(self.paths, self.registry)
        self.require_explicit_approval = require_explicit_approval

    @staticmethod
    def _serialize(result: ToolExecutionResult) -> str:
        return result.model_dump_json(indent=2)

    def _error_result(self, tool_name: str, dataset_name: str | None, exc: Exception) -> str:
        logger.warning("Tool '%s' failed for dataset '%s': %s", tool_name, dataset_name, exc)
        return self._serialize(
            ToolExecutionResult(
                tool_name=tool_name,
                success=False,
                dataset_name=dataset_name,
                summary=f"Tool '{tool_name}' failed: {exc}",
                error=str(exc),
            )
        )

    def build_tools(self) -> list[BaseTool]:
        """Instantiate and return all 9 LangChain BaseTool objects."""
        toolkit = self

        @tool("list_available_datasets")
        def list_available_datasets() -> str:
            """List all configured and locally available industrial predictive maintenance datasets."""
            try:
                summaries = toolkit.registry.list_datasets_summary()
                available = [s["dataset_name"] for s in summaries if s["available_locally"]]
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="list_available_datasets",
                        success=True,
                        summary=f"Found {len(summaries)} configured datasets ({len(available)} available locally).",
                        data={"datasets": summaries},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("list_available_datasets", None, exc)

        @tool("inspect_dataset", args_schema=DatasetNameInput)
        def inspect_dataset(dataset_name: str, subset: str | None = None) -> str:
            """Inspect schema, dimensions, dtypes, missing counts, and sample rows for a dataset."""
            try:
                info = toolkit.registry.inspect_dataset(dataset_name, subset=subset)
                shape = info.get("live_shape")
                summary = (
                    f"Dataset '{dataset_name}' ({info['display_name']}): "
                    + (f"{shape['rows']} rows x {shape['columns']} cols." if shape else "not available locally.")
                )
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="inspect_dataset",
                        success=True,
                        dataset_name=dataset_name,
                        summary=summary,
                        data=info,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("inspect_dataset", dataset_name, exc)

        @tool("get_dataset_metadata", args_schema=DatasetNameInput)
        def get_dataset_metadata(dataset_name: str, subset: str | None = None) -> str:
            """Retrieve registered manifest metadata (checksum, source, license, path, record count) for a dataset."""
            try:
                spec = toolkit.registry.get_spec(dataset_name)
                entry = toolkit.registry.metadata_store.get_entry(spec.name)
                if entry is None:
                    # Register non-destructively if present locally
                    entry = toolkit.registry.register_dataset(spec.name, subset=subset)
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="get_dataset_metadata",
                        success=True,
                        dataset_name=spec.name,
                        summary=f"Metadata status='{entry.status}', records={entry.num_records}, columns={entry.num_columns}.",
                        data=entry.model_dump(mode="json"),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("get_dataset_metadata", dataset_name, exc)

        @tool("generate_eda_report", args_schema=DatasetNameInput)
        def generate_eda_report(dataset_name: str, subset: str | None = None) -> str:
            """Run automated EDA (statistics, correlations, trends, plots) and save JSON + Markdown reports."""
            try:
                summary_dict = toolkit.eda_engine.run(dataset_name, subset=subset, generate_plots=True)
                dims = summary_dict["dimensions"]
                compact_data = {
                    "dimensions": dims,
                    "missing_analysis": summary_dict["missing_analysis"],
                    "duplicate_analysis": summary_dict["duplicate_analysis"],
                    "target_analysis": summary_dict["target_analysis"],
                    "top_correlations": summary_dict["correlation_analysis"].get("top_pairs", [])[:8],
                    "timeseries_analysis": summary_dict["timeseries_analysis"],
                    "json_report_path": summary_dict["json_report_path"],
                    "markdown_report_path": summary_dict["markdown_report_path"],
                    "plot_files": summary_dict["plot_files"],
                }
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="generate_eda_report",
                        success=True,
                        dataset_name=dataset_name,
                        summary=f"Generated EDA report for '{dataset_name}' ({dims['rows']} rows x {dims['columns']} cols) with {len(summary_dict['plot_files'])} plots.",
                        data=compact_data,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("generate_eda_report", dataset_name, exc)

        @tool("validate_dataset", args_schema=DatasetNameInput)
        def validate_dataset(dataset_name: str, subset: str | None = None) -> str:
            """Validate schema, missingness, duplicates, physical ranges, timestamps, and leakage risks."""
            try:
                report = toolkit.quality_engine.validate(dataset_name, subset=subset)
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="validate_dataset",
                        success=True,
                        dataset_name=dataset_name,
                        summary=(
                            f"Validated '{dataset_name}': heuristic_data_quality_score="
                            f"{report['heuristic_data_quality_score']}/100, warnings={len(report['warnings'])}."
                        ),
                        data={
                            "heuristic_data_quality_score": report["heuristic_data_quality_score"],
                            "score_methodology_note": report["score_methodology_note"],
                            "schema_passed": report["schema_validation"]["passed"],
                            "checks": report["checks"],
                            "recommendations": report["recommendations"],
                            "json_report_path": report["json_report_path"],
                            "markdown_report_path": report["markdown_report_path"],
                        },
                        warnings=report["warnings"],
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("validate_dataset", dataset_name, exc)

        @tool("get_data_quality_report", args_schema=DatasetNameInput)
        def get_data_quality_report(dataset_name: str, subset: str | None = None) -> str:
            """Fetch the latest saved Data Quality report for a dataset (or generate it if not yet created)."""
            try:
                spec = toolkit.registry.get_spec(dataset_name)
                json_path = toolkit.paths.reports_quality / f"{spec.name}_quality_report.json"
                if json_path.exists():
                    with json_path.open("r", encoding="utf-8") as handle:
                        report = json.load(handle)
                else:
                    report = toolkit.quality_engine.validate(spec.name, subset=subset)
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="get_data_quality_report",
                        success=True,
                        dataset_name=spec.name,
                        summary=f"Loaded quality report for '{spec.name}' (heuristic score {report['heuristic_data_quality_score']}/100).",
                        data=report,
                        warnings=report.get("warnings", []),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("get_data_quality_report", dataset_name, exc)

        @tool("detect_sensor_anomalies", args_schema=DatasetNameInput)
        def detect_sensor_anomalies(dataset_name: str, subset: str | None = None) -> str:
            """Detect statistical sensor anomalies (IQR & Z-score outliers, spikes, and constant sensors) non-destructively."""
            try:
                spec = toolkit.registry.get_spec(dataset_name)
                df = toolkit.registry.load_dataframe(spec.name, subset=subset)
                sensor_cols = [c for c in spec.sensor_columns if c in df.columns]
                if not sensor_cols:
                    sensor_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]

                outliers = compute_outlier_analysis(df, sensor_cols)
                anomalous_sensors = {
                    col: info for col, info in outliers.items()
                    if info.get("iqr_outliers", 0) > 0 or info.get("zscore_outliers", 0) > 0
                }
                constant_sensors = [c for c in sensor_cols if df[c].nunique(dropna=True) <= 1]

                # Also flag sudden step jumps if time-series
                jump_summary: dict[str, int] = {}
                if spec.time_column and spec.time_column in df.columns:
                    sort_cols = [c for c in [spec.entity_id_column, spec.time_column] if c and c in df.columns]
                    ordered = df.sort_values(sort_cols, kind="mergesort") if sort_cols else df
                    for col in sensor_cols[:10]:
                        if ordered[col].nunique(dropna=True) <= 1:
                            continue
                        diffs = (
                            ordered.groupby(spec.entity_id_column, sort=False)[col].diff()
                            if (spec.entity_id_column and spec.entity_id_column in ordered.columns)
                            else ordered[col].diff()
                        ).dropna()
                        if len(diffs) > 5 and diffs.std() > 0:
                            z_diff = np.abs((diffs - diffs.mean()) / diffs.std())
                            spikes = int((z_diff > 4.0).sum())
                            if spikes > 0:
                                jump_summary[col] = spikes

                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="detect_sensor_anomalies",
                        success=True,
                        dataset_name=spec.name,
                        summary=(
                            f"Anomaly scan on '{spec.name}': {len(anomalous_sensors)}/{len(sensor_cols)} sensors have "
                            f"statistical outliers, {len(constant_sensors)} constant sensors, {len(jump_summary)} sensors with step spikes."
                        ),
                        data={
                            "total_sensors_scanned": len(sensor_cols),
                            "sensors_with_outliers": anomalous_sensors,
                            "constant_sensors": constant_sensors,
                            "step_spike_counts": jump_summary,
                        },
                        warnings=(
                            ["Detected statistical outliers; inspect before clipping as extreme readings can reflect true faults."]
                            if anomalous_sensors else []
                        ),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("detect_sensor_anomalies", dataset_name, exc)

        @tool("preprocess_dataset", args_schema=PreprocessDatasetInput)
        def preprocess_dataset(
            dataset_name: str,
            config: dict[str, Any] | None = None,
            subset: str | None = None,
            approved: bool = True,
        ) -> str:
            """Run leakage-free preprocessing (cleaning, splitting, train-fitted scaling/encoding) and save processed splits."""
            try:
                if toolkit.require_explicit_approval and not approved:
                    return toolkit._serialize(
                        ToolExecutionResult(
                            tool_name="preprocess_dataset",
                            success=False,
                            dataset_name=dataset_name,
                            summary="Approval required before writing preprocessed artifacts.",
                            warnings=["Set approved=True to execute preprocessing."],
                            error="Explicit approval not granted.",
                        )
                    )
                summary = toolkit.preprocessing_pipeline.run(
                    dataset_name=dataset_name,
                    subset=subset,
                    override_config=config or None,
                )
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="preprocess_dataset",
                        success=True,
                        dataset_name=dataset_name,
                        summary=(
                            f"Preprocessed '{dataset_name}' using '{summary['split_strategy_used']}' split: "
                            f"train={summary['split_shapes']['train']['rows']}, "
                            f"val={summary['split_shapes']['val']['rows']}, "
                            f"test={summary['split_shapes']['test']['rows']}."
                        ),
                        data=summary,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("preprocess_dataset", dataset_name, exc)

        @tool("generate_sensor_features", args_schema=FeatureGenerationInput)
        def generate_sensor_features(
            dataset_name: str,
            config: dict[str, Any] | None = None,
            subset: str | None = None,
            use_processed_splits: bool = False,
            approved: bool = True,
        ) -> str:
            """Generate causal time-series and vibration sensor features and save feature catalog."""
            try:
                if toolkit.require_explicit_approval and not approved:
                    return toolkit._serialize(
                        ToolExecutionResult(
                            tool_name="generate_sensor_features",
                            success=False,
                            dataset_name=dataset_name,
                            summary="Approval required before generating and persisting feature datasets.",
                            warnings=["Set approved=True to execute feature engineering."],
                            error="Explicit approval not granted.",
                        )
                    )
                summary = toolkit.feature_pipeline.run(
                    dataset_name=dataset_name,
                    subset=subset,
                    override_config=config or None,
                    use_processed_splits=use_processed_splits,
                )
                compact = {k: v for k, v in summary.items() if k != "feature_catalog"}
                compact["sample_features"] = [f["feature"] for f in summary.get("feature_catalog", [])[:15]]
                return toolkit._serialize(
                    ToolExecutionResult(
                        tool_name="generate_sensor_features",
                        success=True,
                        dataset_name=dataset_name,
                        summary=(
                            f"Generated {summary['num_generated_features']} features for '{dataset_name}' "
                            f"({summary['input_shape']['columns']} -> {summary['output_shape']['columns']} cols)."
                        ),
                        data=compact,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                return toolkit._error_result("generate_sensor_features", dataset_name, exc)

        return [
            list_available_datasets,
            inspect_dataset,
            get_dataset_metadata,
            generate_eda_report,
            validate_dataset,
            get_data_quality_report,
            detect_sensor_anomalies,
            preprocess_dataset,
            generate_sensor_features,
        ]
