"""Automated Data Quality Intelligence engine for industrial sensor datasets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_registry import DatasetRegistry
from src.utils.config import PathConfig, load_pipeline_config
from src.utils.logging_config import get_logger
from src.validation.rules import ValidationRules
from src.validation.schema import DataFrameSchemaValidator

logger = get_logger("validation.data_quality")


class DataQualityEngine:
    """Runs non-destructive data quality diagnostics and produces heuristic quality scores."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        registry: DatasetRegistry | None = None,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.registry = registry or DatasetRegistry(self.paths)
        self.pipeline_config = load_pipeline_config()

    def validate(
        self,
        dataset_name: str,
        df: pd.DataFrame | None = None,
        reference_df: pd.DataFrame | None = None,
        subset: str | None = None,
    ) -> dict[str, Any]:
        """Run full data quality diagnostics and persist JSON + Markdown reports."""
        spec = self.registry.get_spec(dataset_name)
        frame = df if df is not None else self.registry.load_dataframe(dataset_name, subset=subset)
        ds_cfg = self.pipeline_config.datasets.get(spec.name)
        rules = ValidationRules.from_configs(spec, ds_cfg)

        schema_res = DataFrameSchemaValidator(rules).validate(frame)
        missing_diag = self._check_missing(frame)
        duplicate_diag = self._check_duplicates(frame)
        infinite_diag = self._check_infinities(frame)
        constant_diag = self._check_constant_columns(frame)
        category_diag = self._check_unexpected_categories(frame, rules)
        range_diag = self._check_physical_ranges(frame, rules)
        timestamp_diag = self._check_timestamps(frame, rules)
        leakage_diag = self._check_data_leakage(frame, rules, reference_df=reference_df)

        warnings, recommendations = self._build_guidance(
            schema_res=schema_res.model_dump(mode="json"),
            missing=missing_diag,
            duplicates=duplicate_diag,
            infinities=infinite_diag,
            constants=constant_diag,
            categories=category_diag,
            ranges=range_diag,
            timestamps=timestamp_diag,
            leakage=leakage_diag,
        )

        score_details = self._compute_heuristic_quality_score(
            n_rows=max(len(frame), 1),
            n_cols=max(frame.shape[1], 1),
            rules=rules,
            schema_res=schema_res.model_dump(mode="json"),
            missing=missing_diag,
            duplicates=duplicate_diag,
            infinities=infinite_diag,
            constants=constant_diag,
            categories=category_diag,
            ranges=range_diag,
            timestamps=timestamp_diag,
            leakage=leakage_diag,
        )

        report: dict[str, Any] = {
            "dataset_name": spec.name,
            "display_name": spec.display_name,
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "dimensions": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
            "heuristic_data_quality_score": score_details["score"],
            "score_methodology_note": (
                "Heuristic data-hygiene score (0-100) computed from configurable rule penalties "
                "(missingness, duplicates, dtypes, infinities, constant columns, range violations, "
                "timestamp order, and leakage flags). It is NOT a scientifically validated machine-health score."
            ),
            "score_breakdown": score_details["penalties"],
            "schema_validation": schema_res.model_dump(mode="json"),
            "checks": {
                "missing_values": missing_diag,
                "duplicates": duplicate_diag,
                "infinite_values": infinite_diag,
                "constant_columns": constant_diag,
                "unexpected_categories": category_diag,
                "physical_range_violations": range_diag,
                "timestamp_integrity": timestamp_diag,
                "data_leakage_and_contamination": leakage_diag,
            },
            "warnings": warnings,
            "recommendations": recommendations,
        }

        json_path = self.paths.reports_quality / f"{spec.name}_quality_report.json"
        md_path = self.paths.reports_quality / f"{spec.name}_quality_report.md"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        md_path.write_text(self._render_markdown(report), encoding="utf-8")

        report["json_report_path"] = str(json_path)
        report["markdown_report_path"] = str(md_path)
        logger.info(
            "Data quality validation for '%s': heuristic_score=%.2f, warnings=%d",
            spec.name,
            report["heuristic_data_quality_score"],
            len(warnings),
        )
        return report

    @staticmethod
    def _check_missing(df: pd.DataFrame) -> dict[str, Any]:
        total_cells = max(df.shape[0] * max(df.shape[1], 1), 1)
        per_col = {str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
        total_missing = int(sum(per_col.values()))
        return {
            "total_missing_cells": total_missing,
            "missing_pct": round(total_missing / total_cells * 100.0, 4),
            "columns_affected": per_col,
        }

    @staticmethod
    def _check_duplicates(df: pd.DataFrame) -> dict[str, Any]:
        dup_count = int(df.duplicated().sum())
        return {
            "duplicate_rows": dup_count,
            "duplicate_pct": round(dup_count / max(len(df), 1) * 100.0, 4),
        }

    @staticmethod
    def _check_infinities(df: pd.DataFrame) -> dict[str, Any]:
        per_col: dict[str, int] = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            arr = df[col].to_numpy(dtype=float, copy=False)
            inf_cnt = int(np.isinf(arr).sum())
            if inf_cnt > 0:
                per_col[str(col)] = inf_cnt
        return {
            "total_infinite_values": int(sum(per_col.values())),
            "columns_affected": per_col,
        }

    @staticmethod
    def _check_constant_columns(df: pd.DataFrame) -> dict[str, Any]:
        const_cols = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
        return {
            "count": len(const_cols),
            "columns": const_cols,
        }

    @staticmethod
    def _check_unexpected_categories(df: pd.DataFrame, rules: ValidationRules) -> dict[str, Any]:
        violations: dict[str, list[str]] = {}
        for col, allowed in rules.allowed_categories.items():
            if col in df.columns and allowed:
                observed = {str(v) for v in df[col].dropna().unique()}
                unexpected = sorted(observed - set(allowed))
                if unexpected:
                    violations[col] = unexpected
        return {
            "columns_with_unexpected_values": violations,
            "total_unexpected_categories": sum(len(v) for v in violations.values()),
        }

    @staticmethod
    def _check_physical_ranges(df: pd.DataFrame, rules: ValidationRules) -> dict[str, Any]:
        violations: dict[str, dict[str, Any]] = {}
        total_out = 0
        for col, (low, high) in rules.sensor_ranges.items():
            if col not in df.columns:
                continue
            series = pd.to_numeric(df[col], errors="coerce")
            below = int((series < low).sum())
            above = int((series > high).sum())
            cnt = below + above
            if cnt > 0:
                total_out += cnt
                violations[col] = {
                    "configured_range": [low, high],
                    "below_min_count": below,
                    "above_max_count": above,
                    "total_violations": cnt,
                    "observed_min": float(series.min()),
                    "observed_max": float(series.max()),
                }
        return {
            "total_range_violations": total_out,
            "columns_affected": violations,
        }

    @staticmethod
    def _check_timestamps(df: pd.DataFrame, rules: ValidationRules) -> dict[str, Any]:
        tcol = rules.time_column
        ecol = rules.entity_id_column
        if not tcol or tcol not in df.columns:
            return {"applicable": False, "non_monotonic_groups": [], "irregular_step_groups": [], "duplicate_timestamps": 0}

        if pd.api.types.is_numeric_dtype(df[tcol]):
            t_series = pd.to_numeric(df[tcol], errors="coerce")
        else:
            parsed = pd.to_datetime(df[tcol], errors="coerce")
            t_series = parsed.astype("int64") / 1e9

        work = df.copy()
        work["_t_num"] = t_series

        non_monotonic: list[str] = []
        irregular: list[str] = []
        duplicate_ts = 0

        if ecol and ecol in work.columns:
            for entity, grp in work.groupby(ecol, sort=False):
                vals = grp["_t_num"].dropna().to_numpy()
                if len(vals) < 2:
                    continue
                diffs = np.diff(vals)
                if np.any(diffs < 0):
                    non_monotonic.append(str(entity))
                if np.any(diffs == 0):
                    duplicate_ts += int(np.sum(diffs == 0))
                positive_diffs = diffs[diffs > 0]
                if len(positive_diffs) > 1 and np.std(positive_diffs) > 1e-6 * max(float(np.median(positive_diffs)), 1.0):
                    irregular.append(str(entity))
        else:
            vals = work["_t_num"].dropna().to_numpy()
            if len(vals) >= 2:
                diffs = np.diff(vals)
                if np.any(diffs < 0):
                    non_monotonic.append("global")
                duplicate_ts = int(np.sum(diffs == 0))
                positive_diffs = diffs[diffs > 0]
                if len(positive_diffs) > 1 and np.std(positive_diffs) > 1e-6 * max(float(np.median(positive_diffs)), 1.0):
                    irregular.append("global")

        return {
            "applicable": True,
            "time_column": tcol,
            "non_monotonic_groups": non_monotonic[:50],
            "non_monotonic_group_count": len(non_monotonic),
            "irregular_step_groups": irregular[:50],
            "irregular_step_group_count": len(irregular),
            "duplicate_timestamps": duplicate_ts,
        }

    @staticmethod
    def _check_data_leakage(
        df: pd.DataFrame,
        rules: ValidationRules,
        reference_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Detect potential target leakage, proxy IDs, and train/test contamination."""
        flags: list[str] = []
        suspicious_columns: list[str] = []

        # 1. Check if entity ID correlates strongly with target (proxy leakage risk)
        if rules.entity_id_column and rules.entity_id_column in df.columns:
            ecol = rules.entity_id_column
            if pd.api.types.is_numeric_dtype(df[ecol]):
                for tcol in rules.target_columns:
                    if (
                        tcol in df.columns
                        and pd.api.types.is_numeric_dtype(df[tcol])
                        and df[ecol].nunique(dropna=True) > 1
                        and df[tcol].nunique(dropna=True) > 1
                    ):
                        corr = abs(float(df[ecol].corr(df[tcol])))
                        if not np.isnan(corr) and corr > 0.7:
                            flags.append(
                                f"Identifier '{ecol}' has high correlation ({corr:.3f}) with target '{tcol}'; drop ID before modeling."
                            )
                            suspicious_columns.append(ecol)

        # 2. Check for multi-target leakage in AI4I-style datasets (failure sub-modes vs Machine failure)
        if "Machine failure" in df.columns:
            submodes = [c for c in ["TWF", "HDF", "PWF", "OSF", "RNF"] if c in df.columns]
            if submodes:
                flags.append(
                    f"Failure sub-mode columns {submodes} are present alongside 'Machine failure'; exclude sub-modes when predicting overall failure to avoid target leakage."
                )

        # 3. Check exact row or entity overlap with a reference (e.g., test) DataFrame
        contamination: dict[str, Any] = {"checked": reference_df is not None}
        if reference_df is not None:
            common_cols = [c for c in df.columns if c in reference_df.columns]
            if common_cols:
                merged = pd.merge(
                    df[common_cols].drop_duplicates(),
                    reference_df[common_cols].drop_duplicates(),
                    on=common_cols,
                    how="inner",
                )
                overlap_rows = int(len(merged))
                contamination["exact_row_overlap"] = overlap_rows
                if overlap_rows > 0:
                    flags.append(f"Train/test contamination detected: {overlap_rows} exact overlapping rows.")

            if rules.entity_id_column and rules.entity_id_column in df.columns and rules.entity_id_column in reference_df.columns:
                e1 = set(df[rules.entity_id_column].dropna().unique())
                e2 = set(reference_df[rules.entity_id_column].dropna().unique())
                overlap_entities = sorted(str(x) for x in (e1 & e2))
                contamination["entity_overlap_count"] = len(overlap_entities)
                if overlap_entities:
                    flags.append(
                        f"Entity overlap across splits for '{rules.entity_id_column}': {len(overlap_entities)} shared IDs."
                    )

        return {
            "leakage_risk_detected": len(flags) > 0,
            "flags": flags,
            "suspicious_columns": sorted(set(suspicious_columns)),
            "train_test_contamination": contamination,
        }

    @staticmethod
    def _build_guidance(
        schema_res: dict[str, Any],
        missing: dict[str, Any],
        duplicates: dict[str, Any],
        infinities: dict[str, Any],
        constants: dict[str, Any],
        categories: dict[str, Any],
        ranges: dict[str, Any],
        timestamps: dict[str, Any],
        leakage: dict[str, Any],
    ) -> tuple[list[str], list[str]]:
        warnings: list[str] = []
        recommendations: list[str] = []

        if not schema_res["passed"]:
            warnings.append(
                f"Schema validation failed: missing={schema_res['missing_required_columns']}"
            )
            recommendations.append("Verify raw file column mapping and data types before running preprocessing.")

        if missing["total_missing_cells"] > 0:
            warnings.append(
                f"Detected {missing['total_missing_cells']} missing cells ({missing['missing_pct']}%)."
            )
            recommendations.append(
                "Review missingness pattern before imputing; use median/ffill within entity groups rather than dropping rows blindly."
            )

        if duplicates["duplicate_rows"] > 0:
            warnings.append(
                f"Detected {duplicates['duplicate_rows']} exact duplicate rows ({duplicates['duplicate_pct']}%)."
            )
            recommendations.append("Deduplicate exact duplicate records before train/test splitting.")

        if infinities["total_infinite_values"] > 0:
            warnings.append(f"Detected {infinities['total_infinite_values']} infinite numeric values.")
            recommendations.append("Replace +/-inf with NaN and apply configured imputation.")

        if constants["count"] > 0:
            warnings.append(
                f"Detected {constants['count']} constant (zero-variance) columns: {constants['columns']}."
            )
            recommendations.append(
                "Inspect constant columns; consider dropping zero-variance sensors in feature selection while preserving raw data."
            )

        if categories["total_unexpected_categories"] > 0:
            warnings.append(f"Unexpected categorical values found: {categories['columns_with_unexpected_values']}.")
            recommendations.append("Validate upstream sensor/product type encoding or update allowed_categories.")

        if ranges["total_range_violations"] > 0:
            warnings.append(
                f"Detected {ranges['total_range_violations']} sensor readings outside configured physical ranges."
            )
            recommendations.append(
                "Flag out-of-range readings rather than blindly deleting them; extreme values may represent true incipient faults."
            )

        if timestamps.get("applicable"):
            if timestamps["non_monotonic_group_count"] > 0:
                warnings.append(
                    f"Non-monotonic timestamps in {timestamps['non_monotonic_group_count']} entity group(s)."
                )
                recommendations.append("Sort records by entity ID and timestamp prior to lag/rolling feature computation.")
            if timestamps["irregular_step_group_count"] > 0:
                warnings.append(
                    f"Irregular sampling intervals detected in {timestamps['irregular_step_group_count']} group(s)."
                )
                recommendations.append("Verify whether irregular intervals reflect missing cycles or variable sampling.")

        if leakage["leakage_risk_detected"]:
            for flag in leakage["flags"]:
                warnings.append(f"Leakage warning: {flag}")
            recommendations.append(
                "Exclude IDs and secondary failure-mode labels from model inputs; use group-aware or chronological splits."
            )

        if not warnings:
            recommendations.append("No critical data quality issues detected; proceed with non-destructive preprocessing and feature engineering.")

        return warnings, recommendations

    @staticmethod
    def _compute_heuristic_quality_score(
        n_rows: int,
        n_cols: int,
        rules: ValidationRules,
        schema_res: dict[str, Any],
        missing: dict[str, Any],
        duplicates: dict[str, Any],
        infinities: dict[str, Any],
        constants: dict[str, Any],
        categories: dict[str, Any],
        ranges: dict[str, Any],
        timestamps: dict[str, Any],
        leakage: dict[str, Any],
    ) -> dict[str, Any]:
        w = rules.scoring_weights
        penalties: dict[str, float] = {}

        penalties["missing_values"] = min(w.missing_cell_penalty_max, missing["missing_pct"] * 1.5)
        penalties["duplicates"] = min(w.duplicate_row_penalty_max, duplicates["duplicate_pct"] * 2.0)

        invalid_cols = sum(1 for c in schema_res["column_results"] if not c["valid_dtype"])
        penalties["schema_and_dtypes"] = min(20.0, invalid_cols * w.invalid_dtype_penalty_per_col)

        inf_pct = infinities["total_infinite_values"] / max(n_rows * n_cols, 1) * 100.0
        penalties["infinite_values"] = min(w.infinite_value_penalty_max, inf_pct * 5.0)
        penalties["constant_columns"] = min(12.0, constants["count"] * w.constant_column_penalty_per_col)
        penalties["unexpected_categories"] = min(
            w.unexpected_category_penalty_max, categories["total_unexpected_categories"] * 3.0
        )

        range_pct = ranges["total_range_violations"] / max(n_rows * n_cols, 1) * 100.0
        penalties["physical_range_violations"] = min(w.out_of_range_penalty_max, range_pct * 3.0)

        ts_penalty = 0.0
        if timestamps.get("applicable"):
            if timestamps["non_monotonic_group_count"] > 0:
                ts_penalty += w.timestamp_issue_penalty * 0.6
            if timestamps["irregular_step_group_count"] > 0:
                ts_penalty += w.timestamp_issue_penalty * 0.4
        penalties["timestamp_integrity"] = ts_penalty

        # Note: structural leakage awareness flags (like AI4I sub-modes present in raw file) incur a mild advisory penalty
        penalties["leakage_risk"] = (w.leakage_risk_penalty * 0.5) if leakage["leakage_risk_detected"] else 0.0

        total_penalty = sum(penalties.values())
        score = round(max(0.0, 100.0 - total_penalty), 2)
        return {
            "score": score,
            "penalties": {k: round(float(v), 3) for k, v in penalties.items()},
        }

    @staticmethod
    def _render_markdown(report: dict[str, Any]) -> str:
        checks = report["checks"]
        lines = [
            f"# Data Quality Report: {report['display_name']}",
            "",
            f"- **Dataset Key:** `{report['dataset_name']}`",
            f"- **Validated At (UTC):** {report['validated_at']}",
            f"- **Dimensions:** {report['dimensions']['rows']:,} rows x {report['dimensions']['columns']} columns",
            f"- **Heuristic Data Quality Score:** **{report['heuristic_data_quality_score']} / 100**",
            "",
            f"> **Important:** {report['score_methodology_note']}",
            "",
            "## 1. Score Breakdown (Penalties)",
            "",
            "| Rule Category | Penalty Applied |",
            "| --- | ---: |",
        ]
        for k, v in report["score_breakdown"].items():
            lines.append(f"| `{k}` | -{v:.3f} |")

        lines.extend([
            "",
            "## 2. Diagnostic Summary",
            "",
            f"- **Schema Passed:** `{report['schema_validation']['passed']}`",
            f"- **Missing Cells:** {checks['missing_values']['total_missing_cells']} ({checks['missing_values']['missing_pct']}%)",
            f"- **Duplicate Rows:** {checks['duplicates']['duplicate_rows']} ({checks['duplicates']['duplicate_pct']}%)",
            f"- **Infinite Values:** {checks['infinite_values']['total_infinite_values']}",
            f"- **Constant Columns ({checks['constant_columns']['count']}):** {checks['constant_columns']['columns']}",
            f"- **Physical Range Violations:** {checks['physical_range_violations']['total_range_violations']}",
            f"- **Leakage / Contamination Risk:** `{checks['data_leakage_and_contamination']['leakage_risk_detected']}`",
            "",
            "## 3. Warnings",
            "",
        ])
        if report["warnings"]:
            for w in report["warnings"]:
                lines.append(f"- {w}")
        else:
            lines.append("- None")

        lines.extend(["", "## 4. Recommendations", ""])
        for rec in report["recommendations"]:
            lines.append(f"- {rec}")

        lines.append("")
        return "\n".join(lines)
