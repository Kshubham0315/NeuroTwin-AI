"""End-to-end leakage-free preprocessing pipeline orchestrator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.dataset_registry import DatasetRegistry
from src.preprocessing.cleaner import SensorDataCleaner
from src.preprocessing.splitter import DatasetSplitter
from src.preprocessing.transformer import SensorFeatureTransformer
from src.utils.config import DatasetPipelineConfig, PathConfig, load_pipeline_config
from src.utils.logging_config import get_logger

logger = get_logger("preprocessing.pipeline")


class PreprocessingPipeline:
    """Coordinates cleaning, splitting, train-fitted transformation, and artifact persistence."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        registry: DatasetRegistry | None = None,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.registry = registry or DatasetRegistry(self.paths)
        self.pipeline_config = load_pipeline_config()

    def run(
        self,
        dataset_name: str,
        df: pd.DataFrame | None = None,
        subset: str | None = None,
        override_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute reproducible preprocessing without modifying raw data."""
        spec = self.registry.get_spec(dataset_name)
        base_cfg = self.pipeline_config.datasets.get(spec.name, DatasetPipelineConfig())
        if override_config:
            merged = base_cfg.model_dump()
            merged.update(override_config)
            cfg = DatasetPipelineConfig(**merged)
        else:
            cfg = base_cfg

        raw_df = df.copy() if df is not None else self.registry.load_dataframe(spec.name, subset=subset)

        numeric_cols = [c for c in [*spec.sensor_columns, *spec.operational_columns] if c in raw_df.columns]
        if not numeric_cols:
            numeric_cols = [
                str(c) for c in raw_df.select_dtypes(include=["number"]).columns
                if c not in spec.target_columns and c != spec.entity_id_column and c != spec.time_column
            ]

        cleaner = SensorDataCleaner(
            missing_strategy=cfg.missing_strategy,
            drop_duplicates=cfg.drop_duplicates,
            outlier_method=cfg.outlier_method,
            outlier_threshold=cfg.outlier_threshold,
            outlier_treatment=cfg.outlier_treatment,
            entity_col=spec.entity_id_column,
            time_col=spec.time_column,
        )

        # 1. Row-local structural cleaning (no statistics learned across rows)
        cleaned_df, clean_report = cleaner.clean_structural(raw_df, numeric_cols=numeric_cols)
        interim_dir = self.paths.data_interim / spec.name
        interim_dir.mkdir(parents=True, exist_ok=True)
        interim_path = interim_dir / f"{spec.name}_interim.parquet"
        cleaned_df.to_parquet(interim_path, index=False)

        # 2. Leakage-safe splitting before fitting any imputer, outlier fence, scaler, or encoder
        primary_target = spec.target_columns[0] if spec.target_columns else None
        splitter = DatasetSplitter(
            strategy=cfg.split_strategy,
            test_size=cfg.test_size,
            val_size=cfg.val_size,
            random_seed=self.pipeline_config.random_seed,
            entity_col=spec.entity_id_column,
            time_col=spec.time_column,
            target_col=primary_target,
        )
        splits = splitter.split(cleaned_df)

        # 3. Fit cleaner imputation & outlier bounds ONLY on train split
        cleaner.fit(splits.train, sensor_cols=numeric_cols)
        train_clean, train_clean_metrics = cleaner.transform(splits.train, sensor_cols=numeric_cols)
        val_clean, val_clean_metrics = cleaner.transform(splits.val, sensor_cols=numeric_cols)
        test_clean, test_clean_metrics = cleaner.transform(splits.test, sensor_cols=numeric_cols)

        # 4. Fit scaler & encoder ONLY on train split
        transformer = SensorFeatureTransformer(
            scaling_method=cfg.scaling_method,
            encoding_method=cfg.encoding_method,
            drop_constant_columns=cfg.drop_constant_columns,
        )
        transformer.fit(
            train_clean,
            numeric_cols=numeric_cols,
            categorical_cols=[c for c in spec.categorical_columns if c in train_clean.columns],
        )

        train_proc = transformer.transform(train_clean)
        val_proc = transformer.transform(val_clean)
        test_proc = transformer.transform(test_clean)

        # 5. Persist processed splits separately from data/raw
        out_dir = self.paths.data_processed / spec.name
        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / "train.parquet"
        val_path = out_dir / "val.parquet"
        test_path = out_dir / "test.parquet"

        train_proc.to_parquet(train_path, index=False)
        val_proc.to_parquet(val_path, index=False)
        test_proc.to_parquet(test_path, index=False)

        summary: dict[str, Any] = {
            "dataset_name": spec.name,
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "random_seed": self.pipeline_config.random_seed,
            "config_used": cfg.model_dump(),
            "split_strategy_used": splits.strategy,
            "raw_shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
            "structural_cleaning": {
                "duplicates_removed": clean_report.duplicates_removed,
                "infinities_replaced": clean_report.infinities_replaced,
                "sorted_by": clean_report.sorted_by,
            },
            "split_shapes": {
                "train": {"rows": int(train_proc.shape[0]), "columns": int(train_proc.shape[1])},
                "val": {"rows": int(val_proc.shape[0]), "columns": int(val_proc.shape[1])},
                "test": {"rows": int(test_proc.shape[0]), "columns": int(test_proc.shape[1])},
            },
            "split_cleaning_metrics": {
                "train": train_clean_metrics,
                "val": val_clean_metrics,
                "test": test_clean_metrics,
            },
            "transformer_metadata": transformer.get_metadata(),
            "artifacts": {
                "interim_parquet": str(interim_path),
                "train_parquet": str(train_path),
                "val_parquet": str(val_path),
                "test_parquet": str(test_path),
            },
        }

        summary_path = out_dir / "preprocessing_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        summary["summary_path"] = str(summary_path)

        logger.info(
            "Preprocessed '%s' (%s split): train=%s, val=%s, test=%s",
            spec.name,
            splits.strategy,
            train_proc.shape,
            val_proc.shape,
            test_proc.shape,
        )
        return summary
