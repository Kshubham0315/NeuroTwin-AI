"""Shared synthetic fixtures for NeuroTwin-AI Phase 1 tests (no large downloads or API keys needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.dataset_registry import DatasetRegistry
from src.utils.config import PathConfig


@pytest.fixture()
def isolated_paths(tmp_path: Path) -> PathConfig:
    """Create an isolated directory tree mirroring NeuroTwin-AI's layout."""
    cfg = PathConfig(
        root=tmp_path,
        data_raw=tmp_path / "data" / "raw",
        data_interim=tmp_path / "data" / "interim",
        data_processed=tmp_path / "data" / "processed",
        data_features=tmp_path / "data" / "features",
        data_metadata=tmp_path / "data" / "metadata",
        reports_eda=tmp_path / "reports" / "eda",
        reports_quality=tmp_path / "reports" / "data_quality",
        logs_dir=tmp_path / "logs",
        configs_dir=Path(__file__).resolve().parents[1] / "configs",
    )
    cfg.ensure_all()
    return cfg


@pytest.fixture()
def synthetic_ai4i_df() -> pd.DataFrame:
    """Small deterministic AI4I-like tabular dataset with known characteristics."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"M{10000 + i}" for i in range(n)],
        "Type": rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1]),
        "Air temperature [K]": rng.normal(300.0, 2.0, size=n),
        "Process temperature [K]": rng.normal(310.0, 1.5, size=n),
        "Rotational speed [rpm]": rng.normal(1500.0, 120.0, size=n),
        "Torque [Nm]": rng.normal(40.0, 8.0, size=n),
        "Tool wear [min]": np.linspace(0, 220, n),
        "Machine failure": [1 if i % 12 == 0 else 0 for i in range(n)],
        "TWF": [1 if i == 0 else 0 for i in range(n)],
        "HDF": [1 if i == 12 else 0 for i in range(n)],
        "PWF": [0] * n,
        "OSF": [0] * n,
        "RNF": [0] * n,
    })
    return df


@pytest.fixture()
def synthetic_cmapss_df() -> pd.DataFrame:
    """Small deterministic C-MAPSS-like multivariate trajectory dataset (6 engines x 25 cycles)."""
    rng = np.random.default_rng(7)
    rows = []
    for unit_id in range(1, 7):
        n_cycles = 25
        for cyc in range(1, n_cycles + 1):
            row = [
                unit_id,
                cyc,
                round(float(rng.normal(0.0, 0.001)), 4),
                round(float(rng.normal(0.0, 0.0002)), 4),
                100.0,
            ]
            for s_idx in range(1, 22):
                if s_idx in {1, 5, 10, 16, 18, 19}:
                    row.append(100.0)  # Constant sensors like real C-MAPSS
                else:
                    drift = 0.05 * cyc * (1 + 0.1 * s_idx)
                    row.append(round(float(500.0 + s_idx * 10 + drift + rng.normal(0.0, 0.3)), 4))
            rows.append(row)
    cols = ["unit_id", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"] + [
        f"sensor_{i}" for i in range(1, 22)
    ]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture()
def populated_registry(
    isolated_paths: PathConfig,
    synthetic_ai4i_df: pd.DataFrame,
    synthetic_cmapss_df: pd.DataFrame,
) -> DatasetRegistry:
    """Populate isolated raw directories with synthetic AI4I and C-MAPSS files and register them."""
    ai4i_dir = isolated_paths.data_raw / "ai4i"
    ai4i_dir.mkdir(parents=True, exist_ok=True)
    synthetic_ai4i_df.to_csv(ai4i_dir / "ai4i2020.csv", index=False)

    cmapss_dir = isolated_paths.data_raw / "cmapss"
    cmapss_dir.mkdir(parents=True, exist_ok=True)
    synthetic_cmapss_df.to_csv(cmapss_dir / "train_FD001.txt", sep=" ", header=False, index=False)

    reg = DatasetRegistry(paths=isolated_paths, config_path=isolated_paths.configs_dir / "datasets.yaml")
    reg.register_dataset("ai4i")
    reg.register_dataset("cmapss")
    return reg
