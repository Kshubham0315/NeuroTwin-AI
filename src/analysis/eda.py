"""Automated Exploratory Data Analysis (EDA) orchestrator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
from src.data.dataset_registry import DatasetRegistry
from src.utils.config import PathConfig
from src.utils.logging_config import get_logger

logger = get_logger("analysis.eda")


class EDAEngine:
    """Runs automated EDA on any registered or supplied DataFrame and emits JSON + Markdown + plots."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        registry: DatasetRegistry | None = None,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.registry = registry or DatasetRegistry(self.paths)

    def run(
        self,
        dataset_name: str,
        df: pd.DataFrame | None = None,
        subset: str | None = None,
        generate_plots: bool = True,
    ) -> dict[str, Any]:
        """Execute full EDA for a dataset and save JSON, Markdown, and visual artifacts."""
        spec = self.registry.get_spec(dataset_name)
        frame = df if df is not None else self.registry.load_dataframe(dataset_name, subset=subset)

        numeric_cols = [str(c) for c in frame.select_dtypes(include=[np.number]).columns]
        sensor_cols = [c for c in spec.sensor_columns if c in frame.columns] or [
            c for c in numeric_cols if c not in spec.target_columns and c != spec.entity_id_column
        ]

        summary: dict[str, Any] = {
            "dataset_name": spec.name,
            "display_name": spec.display_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dimensions": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
            "columns": [str(c) for c in frame.columns],
            "dtypes": {str(c): str(dt) for c, dt in frame.dtypes.items()},
            "descriptive_statistics": compute_descriptive_statistics(frame, numeric_cols),
            "missing_analysis": compute_missing_analysis(frame),
            "duplicate_analysis": compute_duplicate_analysis(frame, id_column=spec.entity_id_column),
            "unique_analysis": compute_unique_analysis(frame),
            "outlier_analysis": compute_outlier_analysis(frame, sensor_cols),
            "target_analysis": compute_target_analysis(frame, spec.target_columns),
            "correlation_analysis": compute_correlation_analysis(frame, sensor_cols),
            "timeseries_analysis": compute_timeseries_trend_analysis(
                frame,
                entity_col=spec.entity_id_column,
                time_col=spec.time_column,
                sensor_cols=sensor_cols,
            ),
            "plot_files": [],
        }

        if generate_plots and len(frame) > 0:
            summary["plot_files"] = generate_eda_plots(
                df=frame,
                dataset_name=spec.name,
                output_dir=self.paths.reports_eda,
                sensor_cols=sensor_cols,
                target_cols=spec.target_columns,
                entity_col=spec.entity_id_column,
                time_col=spec.time_column,
            )

        json_path = self.paths.reports_eda / f"{spec.name}_eda_summary.json"
        md_path = self.paths.reports_eda / f"{spec.name}_eda_report.md"

        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        md_content = self._render_markdown(summary)
        md_path.write_text(md_content, encoding="utf-8")

        summary["json_report_path"] = str(json_path)
        summary["markdown_report_path"] = str(md_path)
        logger.info("Saved EDA reports for '%s' -> %s, %s", spec.name, json_path, md_path)
        return summary

    @staticmethod
    def _render_markdown(summary: dict[str, Any]) -> str:
        """Render a human-readable Markdown report from the EDA summary dict."""
        dims = summary["dimensions"]
        missing = summary["missing_analysis"]
        dups = summary["duplicate_analysis"]
        ts = summary["timeseries_analysis"]

        lines: list[str] = [
            f"# Exploratory Data Analysis Report: {summary['display_name']}",
            "",
            f"- **Dataset Key:** `{summary['dataset_name']}`",
            f"- **Generated At (UTC):** {summary['generated_at']}",
            f"- **Dimensions:** {dims['rows']:,} rows x {dims['columns']} columns",
            f"- **Total Missing Cells:** {missing['total_missing_cells']} ({missing['total_missing_pct']}%)",
            f"- **Exact Duplicate Rows:** {dups['exact_duplicate_rows']} ({dups['exact_duplicate_pct']}%)",
            "",
            "## 1. Schema & Unique Value Summary",
            "",
            "| Column | Dtype | Missing | Unique Count | Constant? |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for col in summary["columns"]:
            dtype = summary["dtypes"][col]
            m_cnt = missing["per_column"][col]["missing_count"]
            u_info = summary["unique_analysis"][col]
            lines.append(
                f"| `{col}` | `{dtype}` | {m_cnt} | {u_info['unique_count']} | {u_info['is_constant']} |"
            )

        lines.extend(["", "## 2. Descriptive Statistics (Numeric Features)", ""])
        lines.append("| Feature | Mean | Std | Min | Median | Max | Skewness |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for col, st in summary["descriptive_statistics"].items():
            if st.get("count", 0) == 0:
                continue
            lines.append(
                f"| `{col}` | {st['mean']:.4f} | {st['std']:.4f} | {st['min']:.4f} | "
                f"{st['median']:.4f} | {st['max']:.4f} | {st['skewness']:.4f} |"
            )

        lines.extend(["", "## 3. Outlier Analysis (Non-Destructive Diagnostics)", ""])
        lines.append("| Sensor | IQR Outliers | IQR % | Z-Score Outliers (>3σ) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for col, out_info in summary["outlier_analysis"].items():
            lines.append(
                f"| `{col}` | {out_info['iqr_outliers']} | {out_info['iqr_outlier_pct']}% | {out_info['zscore_outliers']} |"
            )

        if summary["target_analysis"]:
            lines.extend(["", "## 4. Target Distribution Analysis", ""])
            for tcol, tinfo in summary["target_analysis"].items():
                lines.append(f"### `{tcol}` ({tinfo['kind']})")
                if tinfo["kind"] == "categorical_or_binary":
                    lines.append(f"- Imbalance Ratio (majority/minority): `{tinfo['imbalance_ratio']}`")
                    for k, v in tinfo["value_counts"].items():
                        pct = tinfo["percentages"][k]
                        lines.append(f"  - Class `{k}`: {v:,} ({pct}%)")
                else:
                    lines.append(
                        f"- Min={tinfo['min']:.2f}, Median={tinfo['median']:.2f}, "
                        f"Mean={tinfo['mean']:.2f}, Max={tinfo['max']:.2f}, Std={tinfo['std']:.2f}"
                    )

        top_pairs = summary["correlation_analysis"].get("top_pairs", [])
        if top_pairs:
            lines.extend(["", "## 5. Top Sensor Correlations (Pearson)", ""])
            lines.append("| Feature 1 | Feature 2 | Pearson r |")
            lines.append("| --- | --- | ---: |")
            for pair in top_pairs[:10]:
                lines.append(f"| `{pair['feature_1']}` | `{pair['feature_2']}` | {pair['pearson_r']:.4f} |")

        if ts.get("applicable"):
            lines.extend(["", "## 6. Time-Series & Trajectory Analysis", ""])
            lines.append(f"- **Time Column:** `{ts['time_column']}` (range: {ts['time_min']} to {ts['time_max']})")
            if "num_entities" in ts:
                tstats = ts["trajectory_length_stats"]
                lines.append(
                    f"- **Entities (`{ts['entity_column']}`):** {ts['num_entities']} "
                    f"(cycles min={tstats['min']}, median={tstats['median']}, mean={tstats['mean']}, max={tstats['max']})"
                )
            if ts.get("sensor_trends"):
                lines.append("")
                lines.append("| Sensor | Correlation with Time | Observed Trend |")
                lines.append("| --- | ---: | --- |")
                for scol, sinfo in ts["sensor_trends"].items():
                    lines.append(f"| `{scol}` | {sinfo['time_correlation']:.4f} | {sinfo['direction']} |")

        if summary["plot_files"]:
            lines.extend(["", "## 7. Generated Visualizations", ""])
            for p in summary["plot_files"]:
                lines.append(f"- `{Path(p).name}` ({p})")

        lines.append("")
        return "\n".join(lines)
