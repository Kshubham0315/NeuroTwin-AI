"""Configurable, leakage-free time-series and sensor feature engineering pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.dataset_registry import DatasetRegistry
from src.features.rolling_features import generate_rolling_features
from src.features.sensor_features import generate_sensor_features
from src.features.time_features import generate_time_features
from src.utils.config import DatasetPipelineConfig, PathConfig, load_pipeline_config
from src.utils.logging_config import get_logger

logger = get_logger("features.pipeline")


class FeatureEngineeringPipeline:
    """Generates causal machine-health features and stores them under data/features/."""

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
        use_processed_splits: bool = False,
    ) -> dict[str, Any]:
        """Run feature engineering while preserving entity boundaries and causal temporal order."""
        spec = self.registry.get_spec(dataset_name)
        base_cfg = self.pipeline_config.datasets.get(spec.name, DatasetPipelineConfig())
        if override_config:
            merged = base_cfg.model_dump()
            merged.update(override_config)
            cfg = DatasetPipelineConfig(**merged)
        else:
            cfg = base_cfg

        out_dir = self.paths.data_features / spec.name
        out_dir.mkdir(parents=True, exist_ok=True)

        if use_processed_splits and df is None:
            return self._run_on_processed_splits(spec.name, cfg, out_dir)

        frame = df.copy() if df is not None else self.registry.load_dataframe(spec.name, subset=subset)
        engineered, catalog = self._engineer_frame(
            frame=frame,
            sensor_cols=[c for c in spec.sensor_columns if c in frame.columns],
            entity_col=spec.entity_id_column,
            time_col=spec.time_column,
            cfg=cfg,
        )

        feat_path = out_dir / f"{spec.name}_features.parquet"
        engineered.to_parquet(feat_path, index=False)

        return self._save_metadata(
            dataset_name=spec.name,
            out_dir=out_dir,
            cfg=cfg,
            catalog=catalog,
            input_shape=(int(frame.shape[0]), int(frame.shape[1])),
            output_shape=(int(engineered.shape[0]), int(engineered.shape[1])),
            artifact_paths={"features_parquet": str(feat_path)},
        )

    def _run_on_processed_splits(
        self,
        dataset_name: str,
        cfg: DatasetPipelineConfig,
        out_dir: Path,
    ) -> dict[str, Any]:
        """Engineer features independently on each processed split to guarantee zero cross-split leakage."""
        spec = self.registry.get_spec(dataset_name)
        proc_dir = self.paths.data_processed / spec.name
        artifact_paths: dict[str, str] = {}
        catalog: list[dict[str, str]] = []
        in_rows = 0
        out_rows = 0
        in_cols = 0
        out_cols = 0

        for split_name in ["train", "val", "test"]:
            split_file = proc_dir / f"{split_name}.parquet"
            if not split_file.exists():
                continue
            part = pd.read_parquet(split_file)
            if part.empty:
                continue
            sensor_cols = [c for c in spec.sensor_columns if c in part.columns]
            engineered, split_catalog = self._engineer_frame(
                frame=part,
                sensor_cols=sensor_cols,
                entity_col=spec.entity_id_column,
                time_col=spec.time_column,
                cfg=cfg,
            )
            target_file = out_dir / f"{split_name}_features.parquet"
            engineered.to_parquet(target_file, index=False)
            artifact_paths[f"{split_name}_features_parquet"] = str(target_file)
            if not catalog:
                catalog = split_catalog
            in_rows += int(part.shape[0])
            out_rows += int(engineered.shape[0])
            in_cols = int(part.shape[1])
            out_cols = int(engineered.shape[1])

        if not artifact_paths:
            raise FileNotFoundError(
                f"No processed splits found in {proc_dir}. Run preprocessing first or pass use_processed_splits=False."
            )

        return self._save_metadata(
            dataset_name=spec.name,
            out_dir=out_dir,
            cfg=cfg,
            catalog=catalog,
            input_shape=(in_rows, in_cols),
            output_shape=(out_rows, out_cols),
            artifact_paths=artifact_paths,
        )

    def _engineer_frame(
        self,
        frame: pd.DataFrame,
        sensor_cols: list[str],
        entity_col: str | None,
        time_col: str | None,
        cfg: DatasetPipelineConfig,
    ) -> tuple[pd.DataFrame, list[dict[str, str]]]:
        """Apply sorting + rolling + lag/diff + domain/vibration features causally."""
        work = frame.copy()
        sort_cols = [c for c in [entity_col, time_col] if c and c in work.columns]
        if sort_cols:
            work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        # Only group by entity_col if entities actually contain multiple observations (e.g. C-MAPSS units),
        # not when entity_col is a per-row unique ID (e.g. AI4I UDI).
        effective_entity_col = (
            entity_col
            if (entity_col and entity_col in work.columns and work[entity_col].nunique(dropna=True) < len(work))
            else None
        )

        # Skip constant sensors to avoid meaningless flat features
        active_sensors = [c for c in sensor_cols if c in work.columns and work[c].nunique(dropna=True) > 1]
        if not active_sensors:
            active_sensors = [c for c in sensor_cols if c in work.columns]

        # Use deterministic column order (no global variance ranking) to prevent any cross-row/future leakage
        selected_sensors = active_sensors[:10] if len(active_sensors) > 10 else active_sensors

        work, roll_cat = generate_rolling_features(
            work,
            sensor_cols=selected_sensors,
            windows=cfg.rolling_windows,
            ema_alphas=cfg.ema_alphas,
            entity_col=effective_entity_col,
            min_periods=cfg.min_periods,
            include_trend=True,
        )
        work, time_cat = generate_time_features(
            work,
            sensor_cols=selected_sensors,
            lag_steps=cfg.lag_steps,
            entity_col=effective_entity_col,
            time_col=time_col,
        )
        work, sensor_cat = generate_sensor_features(
            work,
            sensor_cols=selected_sensors,
            entity_col=effective_entity_col,
            vibration_window=cfg.rolling_windows[0] if cfg.rolling_windows else 10,
            include_vibration_indicators=True,
        )
        return work, [*roll_cat, *time_cat, *sensor_cat]

    @staticmethod
    def _save_metadata(
        dataset_name: str,
        out_dir: Path,
        cfg: DatasetPipelineConfig,
        catalog: list[dict[str, str]],
        input_shape: tuple[int, int],
        output_shape: tuple[int, int],
        artifact_paths: dict[str, str],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "dataset_name": dataset_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_shape": {"rows": input_shape[0], "columns": input_shape[1]},
            "output_shape": {"rows": output_shape[0], "columns": output_shape[1]},
            "num_generated_features": len(catalog),
            "config_used": cfg.model_dump(),
            "artifacts": artifact_paths,
            "feature_catalog": catalog,
        }
        cat_json = out_dir / "feature_catalog.json"
        cat_md = out_dir / "feature_catalog.md"
        with cat_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        lines = [
            f"# Feature Catalog: {dataset_name.upper()}",
            "",
            f"- **Input Shape:** {input_shape[0]:,} x {input_shape[1]}",
            f"- **Output Shape:** {output_shape[0]:,} x {output_shape[1]}",
            f"- **Generated Features:** {len(catalog)}",
            "",
            "| Feature Name | Mathematical Formula | Engineering Interpretation |",
            "| --- | --- | --- |",
        ]
        for item in catalog:
            lines.append(f"| `{item['feature']}` | `{item['formula']}` | {item['interpretation']} |")
        lines.append("")
        cat_md.write_text("\n".join(lines), encoding="utf-8")

        summary["feature_catalog_json"] = str(cat_json)
        summary["feature_catalog_md"] = str(cat_md)
        logger.info(
            "Generated %d features for '%s' (%dx%d -> %dx%d)",
            len(catalog),
            dataset_name,
            input_shape[0],
            input_shape[1],
            output_shape[0],
            output_shape[1],
        )
        return summary
