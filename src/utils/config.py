"""Configuration models and YAML/env loaders for NeuroTwin-AI Phase 1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


class PathConfig(BaseModel):
    """Canonical directory layout for NeuroTwin-AI."""

    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_interim: Path = PROJECT_ROOT / "data" / "interim"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_features: Path = PROJECT_ROOT / "data" / "features"
    data_metadata: Path = PROJECT_ROOT / "data" / "metadata"
    reports_eda: Path = PROJECT_ROOT / "reports" / "eda"
    reports_quality: Path = PROJECT_ROOT / "reports" / "data_quality"
    logs_dir: Path = PROJECT_ROOT / "logs"
    configs_dir: Path = PROJECT_ROOT / "configs"

    def ensure_all(self) -> None:
        """Create all managed directories if they do not exist."""
        for field_name in type(self).model_fields:
            path = getattr(self, field_name)
            if isinstance(path, Path):
                path.mkdir(parents=True, exist_ok=True)


class DatasetSpec(BaseModel):
    """Configuration definition for a supported industrial dataset."""

    name: str
    display_name: str
    description: str
    source_name: str
    official_url: str
    download_url: str | None = None
    fallback_urls: list[str] = Field(default_factory=list)
    mirror_base_url: str | None = None
    mirror_files: list[str] = Field(default_factory=list)
    license: str
    file_format: str
    archive_type: str | None = None
    raw_subdir: str
    primary_file: str
    expected_sha256: str | None = None
    manual_instructions: str = ""
    dataset_type: str = "tabular"
    entity_id_column: str | None = None
    time_column: str | None = None
    target_columns: list[str] = Field(default_factory=list)
    sensor_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    operational_columns: list[str] = Field(default_factory=list)


class DatasetPipelineConfig(BaseModel):
    """Dataset-specific preprocessing, validation, and feature settings."""

    missing_strategy: str = "median"
    drop_duplicates: bool = True
    outlier_method: str = "iqr"
    outlier_threshold: float = 3.0
    outlier_treatment: str = "flag"  # "flag", "clip", or "none"
    scaling_method: str = "standard"  # "standard", "minmax", "robust", "none"
    encoding_method: str = "onehot"  # "onehot", "ordinal", "none"
    split_strategy: str = "stratified"  # "stratified", "group_time", "chronological"
    test_size: float = 0.2
    val_size: float = 0.1
    rolling_windows: list[int] = Field(default_factory=lambda: [5, 10, 20])
    lag_steps: list[int] = Field(default_factory=lambda: [1, 2, 3])
    ema_alphas: list[float] = Field(default_factory=lambda: [0.2, 0.5])
    min_periods: int = 1
    sensor_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    allowed_categories: dict[str, list[str]] = Field(default_factory=dict)
    drop_constant_columns: bool = False


class PipelineConfig(BaseModel):
    """Global pipeline configuration loaded from configs/pipeline.yaml."""

    random_seed: int = int(os.getenv("NEUROTWIN_RANDOM_SEED", "42"))
    default_subset: str = "FD001"
    datasets: dict[str, DatasetPipelineConfig] = Field(default_factory=dict)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file safely into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_dataset_configs(config_path: Path | None = None) -> dict[str, DatasetSpec]:
    """Load dataset specifications from configs/datasets.yaml."""
    path = config_path or (PROJECT_ROOT / "configs" / "datasets.yaml")
    raw = load_yaml(path)
    specs: dict[str, DatasetSpec] = {}
    for key, val in raw.get("datasets", {}).items():
        specs[key] = DatasetSpec(name=key, **val)
    return specs


def load_pipeline_config(config_path: Path | None = None) -> PipelineConfig:
    """Load preprocessing, validation, and feature configs from configs/pipeline.yaml."""
    path = config_path or (PROJECT_ROOT / "configs" / "pipeline.yaml")
    raw = load_yaml(path)
    return PipelineConfig(**raw)
