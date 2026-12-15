"""Tests for dataset acquisition, metadata manifest persistence, and registry loading."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.acquisition import DatasetAcquirer, DatasetAcquisitionError
from src.data.dataset_registry import DatasetNotAvailableError, DatasetRegistry
from src.data.metadata import MetadataStore, compute_sha256


def test_registry_and_metadata_registration(populated_registry: DatasetRegistry) -> None:
    summaries = populated_registry.list_datasets_summary()
    names = {s["dataset_name"]: s for s in summaries}
    assert names["ai4i"]["available_locally"] is True
    assert names["ai4i"]["num_records"] == 60
    assert names["cmapss"]["available_locally"] is True
    assert names["cmapss"]["num_records"] == 150

    ai4i_df = populated_registry.load_dataframe("ai4i")
    assert ai4i_df.shape == (60, 14)

    cmapss_df = populated_registry.load_dataframe("cmapss")
    assert "RUL" in cmapss_df.columns
    assert cmapss_df.shape == (150, 27)
    assert cmapss_df.loc[cmapss_df["unit_id"] == 1, "RUL"].max() == 24


def test_manual_acquisition_csv_and_duplicate_skip(isolated_paths: PathConfig, tmp_path: Path, synthetic_ai4i_df: pd.DataFrame) -> None:  # type: ignore[name-defined]
    manual_csv = tmp_path / "ai4i2020.csv"
    synthetic_ai4i_df.to_csv(manual_csv, index=False)

    reg = DatasetRegistry(paths=isolated_paths, config_path=isolated_paths.configs_dir / "datasets.yaml")
    acq = DatasetAcquirer(paths=isolated_paths, registry=reg)

    entry = acq.acquire("ai4i", manual_file=manual_csv)
    assert entry.status == "acquired"
    assert entry.file_checksum_sha256 == compute_sha256(isolated_paths.data_raw / "ai4i" / "ai4i2020.csv")

    # Calling acquire again without force must reuse local file without re-downloading
    entry_cached = acq.acquire("ai4i")
    assert entry_cached.file_checksum_sha256 == entry.file_checksum_sha256


def test_manual_zip_acquisition_and_failed_download_not_silent(
    isolated_paths: PathConfig, tmp_path: Path, synthetic_cmapss_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "cmapss_manual.zip"
    txt_tmp = tmp_path / "train_FD001.txt"
    synthetic_cmapss_df.to_csv(txt_tmp, sep=" ", header=False, index=False)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(txt_tmp, arcname="train_FD001.txt")

    reg = DatasetRegistry(paths=isolated_paths, config_path=isolated_paths.configs_dir / "datasets.yaml")
    acq = DatasetAcquirer(paths=isolated_paths, registry=reg)

    entry = acq.acquire("cmapss", manual_file=zip_path)
    assert entry.status == "acquired"
    assert entry.num_records == 150

    # Verify missing dataset raises explicit error on load
    with pytest.raises(DatasetNotAvailableError):
        reg.load_dataframe("ims_bearing")

    # Verify failed HTTP download logs/registers download_failed and raises rather than silently skipping
    def fail_get(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ConnectionError("Simulated offline network")

    monkeypatch.setattr("src.data.acquisition.requests.get", fail_get)
    with pytest.raises(DatasetAcquisitionError):
        acq.acquire("ai4i", force=True)

    store = MetadataStore(isolated_paths.data_metadata)
    failed_entry = store.get_entry("ai4i")
    assert failed_entry is not None
    assert failed_entry.status == "download_failed"
