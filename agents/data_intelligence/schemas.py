"""Pydantic input/output schemas for the Data Intelligence Agent and its tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DatasetNameInput(BaseModel):
    """Input schema requiring a registered dataset name."""

    dataset_name: str = Field(..., description="Registered dataset key, e.g. 'ai4i' or 'cmapss'.")
    subset: str | None = Field(default=None, description="Optional dataset subset such as 'FD001'.")


class PreprocessDatasetInput(BaseModel):
    """Input schema for preprocess_dataset tool."""

    dataset_name: str = Field(..., description="Registered dataset key, e.g. 'ai4i' or 'cmapss'.")
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional overrides matching DatasetPipelineConfig (e.g. scaling_method, outlier_treatment).",
    )
    subset: str | None = Field(default=None, description="Optional dataset subset such as 'FD001'.")
    approved: bool = Field(
        default=True,
        description="Explicit approval flag to execute preprocessing and write processed artifacts.",
    )


class FeatureGenerationInput(BaseModel):
    """Input schema for generate_sensor_features tool."""

    dataset_name: str = Field(..., description="Registered dataset key, e.g. 'ai4i' or 'cmapss'.")
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional overrides such as rolling_windows, lag_steps, ema_alphas.",
    )
    subset: str | None = Field(default=None, description="Optional dataset subset such as 'FD001'.")
    use_processed_splits: bool = Field(
        default=False,
        description="If true, compute features independently on processed train/val/test splits.",
    )
    approved: bool = Field(
        default=True,
        description="Explicit approval flag to execute feature generation.",
    )


class ToolExecutionResult(BaseModel):
    """Standardized JSON envelope returned by every Data Intelligence Agent tool."""

    tool_name: str
    success: bool
    dataset_name: str | None = None
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class AgentExecutionResponse(BaseModel):
    """Structured final JSON response from DataIntelligenceAgent."""

    query: str
    provider_used: str
    model_used: str
    status: str
    answer: str
    tools_invoked: list[str] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    execution_log_path: str | None = None
