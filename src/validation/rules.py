"""Configurable validation rules and physical constraints for industrial sensor data."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.utils.config import DatasetPipelineConfig, DatasetSpec


class ScoringWeights(BaseModel):
    """Documented penalty weights for the heuristic data quality score (0-100)."""

    missing_cell_penalty_max: float = 25.0
    duplicate_row_penalty_max: float = 15.0
    invalid_dtype_penalty_per_col: float = 5.0
    infinite_value_penalty_max: float = 15.0
    constant_column_penalty_per_col: float = 2.0
    unexpected_category_penalty_max: float = 10.0
    out_of_range_penalty_max: float = 15.0
    timestamp_issue_penalty: float = 10.0
    leakage_risk_penalty: float = 10.0


class ValidationRules(BaseModel):
    """Dataset validation rules derived from DatasetSpec and PipelineConfig."""

    dataset_name: str
    required_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    entity_id_column: str | None = None
    time_column: str | None = None
    target_columns: list[str] = Field(default_factory=list)
    sensor_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    allowed_categories: dict[str, list[str]] = Field(default_factory=dict)
    missing_warn_pct: float = 1.0
    missing_fail_pct: float = 20.0
    duplicate_warn_pct: float = 0.5
    scoring_weights: ScoringWeights = Field(default_factory=ScoringWeights)

    @classmethod
    def from_configs(
        cls,
        spec: DatasetSpec,
        pipeline_cfg: DatasetPipelineConfig | None = None,
    ) -> "ValidationRules":
        """Build ValidationRules from dataset spec and pipeline config."""
        cfg = pipeline_cfg or DatasetPipelineConfig()
        required = []
        if spec.entity_id_column:
            required.append(spec.entity_id_column)
        if spec.time_column:
            required.append(spec.time_column)
        required.extend(spec.sensor_columns)
        required.extend(spec.categorical_columns)

        numeric = [c for c in [*spec.sensor_columns, *spec.operational_columns] if c]
        if spec.time_column:
            numeric.append(spec.time_column)

        return cls(
            dataset_name=spec.name,
            required_columns=list(dict.fromkeys(required)),
            numeric_columns=list(dict.fromkeys(numeric)),
            categorical_columns=list(spec.categorical_columns),
            entity_id_column=spec.entity_id_column,
            time_column=spec.time_column,
            target_columns=list(spec.target_columns),
            sensor_ranges=dict(cfg.sensor_ranges),
            allowed_categories=dict(cfg.allowed_categories),
        )
