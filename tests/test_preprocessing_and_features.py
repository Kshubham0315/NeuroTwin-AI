"""Tests for leakage-free preprocessing, splitting, and causal time-series feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset_registry import DatasetRegistry
from src.features.feature_pipeline import FeatureEngineeringPipeline
from src.preprocessing.pipeline import PreprocessingPipeline
from src.preprocessing.splitter import DatasetSplitter
from src.preprocessing.transformer import SensorFeatureTransformer


def test_scaler_fits_only_on_train_split_no_leakage() -> None:
    train_df = pd.DataFrame({"s1": [0.0, 1.0, 2.0, 3.0], "cat": ["A", "B", "A", "B"]})
    test_df = pd.DataFrame({"s1": [1000.0, 2000.0], "cat": ["A", "UNSEEN"]})

    transformer = SensorFeatureTransformer(scaling_method="standard", encoding_method="onehot")
    transformer.fit(train_df, numeric_cols=["s1"], categorical_cols=["cat"])

    train_out = transformer.transform(train_df)
    test_out = transformer.transform(test_df)

    # Train mean should be 0.0, while test values should be scaled using train mean (1.5), NOT test mean (1500)
    assert np.isclose(train_out["s1"].mean(), 0.0, atol=1e-7)
    assert test_out["s1"].iloc[0] > 100.0
    # Unseen category must not crash and must encode to all-zeros
    assert test_out.loc[1, ["cat_A", "cat_B"]].sum() == 0.0


def test_group_and_chronological_splits_prevent_overlap(synthetic_cmapss_df: pd.DataFrame) -> None:
    group_splitter = DatasetSplitter(
        strategy="group_time",
        test_size=0.33,
        val_size=0.17,
        random_seed=42,
        entity_col="unit_id",
        time_col="time_cycles",
    )
    res = group_splitter.split(synthetic_cmapss_df)
    train_units = set(res.train["unit_id"].unique())
    val_units = set(res.val["unit_id"].unique())
    test_units = set(res.test["unit_id"].unique())
    assert train_units.isdisjoint(test_units)
    assert train_units.isdisjoint(val_units)
    assert val_units.isdisjoint(test_units)

    single_unit = synthetic_cmapss_df[synthetic_cmapss_df["unit_id"] == 1].copy()
    chrono_splitter = DatasetSplitter(
        strategy="chronological",
        test_size=0.2,
        val_size=0.2,
        time_col="time_cycles",
    )
    c_res = chrono_splitter.split(single_unit)
    assert c_res.train["time_cycles"].max() < c_res.val["time_cycles"].min()
    assert c_res.val["time_cycles"].max() < c_res.test["time_cycles"].min()


def test_preprocessing_pipeline_preserves_raw_and_writes_processed(populated_registry: DatasetRegistry) -> None:
    raw_before = populated_registry.load_dataframe("ai4i").copy()
    pipeline = PreprocessingPipeline(paths=populated_registry.paths, registry=populated_registry)
    summary = pipeline.run("ai4i")

    assert Path(summary["artifacts"]["train_parquet"]).exists()
    assert Path(summary["artifacts"]["test_parquet"]).exists()
    raw_after = populated_registry.load_dataframe("ai4i")
    pd.testing.assert_frame_equal(raw_before, raw_after)


def test_feature_engineering_causal_and_entity_isolated(
    populated_registry: DatasetRegistry, synthetic_cmapss_df: pd.DataFrame
) -> None:
    feat_pipe = FeatureEngineeringPipeline(paths=populated_registry.paths, registry=populated_registry)
    summary = feat_pipe.run("cmapss", df=synthetic_cmapss_df)

    feat_path = Path(summary["artifacts"]["features_parquet"])
    assert feat_path.exists()
    assert Path(summary["feature_catalog_md"]).exists()

    out_base = pd.read_parquet(feat_path)
    assert "history_obs_count" in out_base.columns
    assert "has_full_window" in out_base.columns

    # Future leakage & cross-entity isolation check:
    # Perturb unit_id=1 at cycle >= 20 and unit_id=2 everywhere
    perturbed = synthetic_cmapss_df.copy()
    perturbed.loc[(perturbed["unit_id"] == 1) & (perturbed["time_cycles"] >= 20), "sensor_2"] = 99999.0
    perturbed.loc[perturbed["unit_id"] == 2, "sensor_2"] = -99999.0

    summary_p = feat_pipe.run("cmapss", df=perturbed)
    out_p = pd.read_parquet(summary_p["artifacts"]["features_parquet"])

    # Unit 1 cycles 1..19 must be IDENTICAL (zero future leakage, zero cross-entity bleed)
    mask_early_u1 = (out_base["unit_id"] == 1) & (out_base["time_cycles"] <= 19)
    pd.testing.assert_frame_equal(
        out_base.loc[mask_early_u1].reset_index(drop=True),
        out_p.loc[mask_early_u1].reset_index(drop=True),
    )
