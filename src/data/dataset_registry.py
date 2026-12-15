"""Dataset registry and standardized dataset loaders for NeuroTwin-AI Phase 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.metadata import DatasetManifestEntry, MetadataStore, compute_sha256
from src.utils.config import DatasetSpec, PathConfig, load_dataset_configs
from src.utils.logging_config import get_logger

logger = get_logger("data.registry")

CMAPSS_COLUMNS = (
    ["unit_id", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


class DatasetNotAvailableError(FileNotFoundError):
    """Raised when a requested dataset is not present locally."""


class DatasetRegistry:
    """Central registry for inspecting, registering, and loading NeuroTwin-AI datasets."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.specs: dict[str, DatasetSpec] = load_dataset_configs(config_path)
        self.metadata_store = MetadataStore(self.paths.data_metadata)

    def list_configured_datasets(self) -> list[str]:
        """Return all dataset keys defined in configs/datasets.yaml."""
        return list(self.specs.keys())

    def get_spec(self, dataset_name: str) -> DatasetSpec:
        """Return the DatasetSpec for a given dataset name."""
        key = dataset_name.lower().strip()
        if key not in self.specs:
            available = ", ".join(self.specs.keys())
            raise KeyError(f"Unknown dataset '{dataset_name}'. Available: {available}")
        return self.specs[key]

    def resolve_primary_path(self, dataset_name: str, subset: str | None = None) -> Path:
        """Resolve the primary raw data file path for a dataset."""
        spec = self.get_spec(dataset_name)
        raw_dir = self.paths.data_raw / spec.raw_subdir
        if spec.name == "cmapss" and subset:
            candidate = raw_dir / f"train_{subset.upper()}.txt"
            if candidate.exists():
                return candidate
        return raw_dir / spec.primary_file

    def register_dataset(
        self,
        dataset_name: str,
        file_path: Path | None = None,
        status: str = "acquired",
        notes: str = "",
        subset: str | None = None,
    ) -> DatasetManifestEntry:
        """Inspect a local dataset file and register/update its manifest entry."""
        spec = self.get_spec(dataset_name)
        target_path = file_path or self.resolve_primary_path(dataset_name, subset=subset)

        if not target_path.exists():
            entry = DatasetManifestEntry(
                dataset_name=spec.name,
                display_name=spec.display_name,
                source=spec.source_name,
                official_url=spec.official_url,
                license=spec.license,
                file_path=str(target_path),
                file_checksum_sha256=None,
                file_format=spec.file_format,
                file_size_bytes=None,
                num_records=None,
                num_columns=None,
                columns=[],
                status="manual_required" if status == "acquired" else status,  # type: ignore[arg-type]
                notes=notes or spec.manual_instructions,
            )
            self.metadata_store.upsert_entry(entry)
            self.metadata_store.write_dataset_metadata_file(entry)
            return entry

        if target_path.is_dir():
            extra_files = sorted(str(p) for p in target_path.rglob("*") if p.is_file())
            entry = DatasetManifestEntry(
                dataset_name=spec.name,
                display_name=spec.display_name,
                source=spec.source_name,
                official_url=spec.official_url,
                license=spec.license,
                file_path=str(target_path),
                file_checksum_sha256=None,
                file_format=spec.file_format,
                file_size_bytes=sum(Path(f).stat().st_size for f in extra_files),
                num_records=len(extra_files),
                num_columns=len(spec.sensor_columns),
                columns=spec.sensor_columns,
                status=status,  # type: ignore[arg-type]
                notes=notes or f"Directory dataset containing {len(extra_files)} files.",
                extra_files=extra_files[:50],
            )
            self.metadata_store.upsert_entry(entry)
            self.metadata_store.write_dataset_metadata_file(entry)
            return entry

        checksum = compute_sha256(target_path)
        size_bytes = target_path.stat().st_size
        df = self.load_dataframe(dataset_name, subset=subset, file_path=target_path)

        raw_dir = self.paths.data_raw / spec.raw_subdir
        extra_files = sorted(
            str(p.relative_to(self.paths.root))
            for p in raw_dir.glob("*")
            if p.is_file() and p.resolve() != target_path.resolve()
        )

        entry = DatasetManifestEntry(
            dataset_name=spec.name,
            display_name=spec.display_name,
            source=spec.source_name,
            official_url=spec.official_url,
            license=spec.license,
            file_path=str(target_path),
            file_checksum_sha256=checksum,
            file_format=spec.file_format,
            file_size_bytes=size_bytes,
            num_records=int(df.shape[0]),
            num_columns=int(df.shape[1]),
            columns=[str(c) for c in df.columns],
            status=status,  # type: ignore[arg-type]
            notes=notes,
            extra_files=extra_files,
        )
        self.metadata_store.upsert_entry(entry)
        self.metadata_store.write_dataset_metadata_file(entry)
        logger.info(
            "Registered dataset '%s': %d rows x %d cols (sha256=%s...)",
            spec.name,
            df.shape[0],
            df.shape[1],
            checksum[:12],
        )
        return entry

    def load_dataframe(
        self,
        dataset_name: str,
        subset: str | None = None,
        file_path: Path | None = None,
        include_rul: bool = True,
    ) -> pd.DataFrame:
        """Load a registered raw dataset into a standardized pandas DataFrame."""
        spec = self.get_spec(dataset_name)
        target_path = file_path or self.resolve_primary_path(dataset_name, subset=subset)

        if not target_path.exists():
            raise DatasetNotAvailableError(
                f"Dataset '{dataset_name}' not found at {target_path}. "
                f"Manual instructions: {spec.manual_instructions}"
            )

        if spec.name == "ai4i":
            df = pd.read_csv(target_path)
            return df

        if spec.name == "cmapss":
            df = pd.read_csv(
                target_path,
                sep=r"\s+",
                header=None,
                names=CMAPSS_COLUMNS,
                engine="python",
            )
            # Drop trailing empty columns if any whitespace artifacts appear
            df = df.dropna(axis=1, how="all")
            if include_rul and target_path.name.startswith("train_"):
                max_cycles = df.groupby("unit_id")["time_cycles"].transform("max")
                df["RUL"] = max_cycles - df["time_cycles"]
            return df

        # Generic CSV/TXT fallback
        if target_path.suffix.lower() == ".csv":
            return pd.read_csv(target_path)
        if target_path.suffix.lower() in {".parquet", ".pq"}:
            return pd.read_parquet(target_path)
        return pd.read_csv(target_path, sep=None, engine="python")

    def list_datasets_summary(self) -> list[dict[str, Any]]:
        """Return a structured summary of all configured and registered datasets."""
        manifest = self.metadata_store.load_manifest()
        summaries: list[dict[str, Any]] = []
        for name, spec in self.specs.items():
            entry = manifest.datasets.get(name)
            primary_path = self.resolve_primary_path(name)
            exists = primary_path.exists()
            summaries.append(
                {
                    "dataset_name": name,
                    "display_name": spec.display_name,
                    "dataset_type": spec.dataset_type,
                    "available_locally": exists,
                    "status": entry.status if entry else ("acquired" if exists else "not_acquired"),
                    "num_records": entry.num_records if entry else None,
                    "num_columns": entry.num_columns if entry else None,
                    "file_path": str(primary_path),
                    "source": spec.source_name,
                    "license": spec.license,
                }
            )
        return summaries

    def inspect_dataset(self, dataset_name: str, subset: str | None = None) -> dict[str, Any]:
        """Return detailed metadata and structural overview for a dataset."""
        spec = self.get_spec(dataset_name)
        entry = self.metadata_store.get_entry(spec.name)
        primary_path = self.resolve_primary_path(spec.name, subset=subset)

        info: dict[str, Any] = {
            "dataset_name": spec.name,
            "display_name": spec.display_name,
            "description": spec.description,
            "dataset_type": spec.dataset_type,
            "source": spec.source_name,
            "official_url": spec.official_url,
            "license": spec.license,
            "entity_id_column": spec.entity_id_column,
            "time_column": spec.time_column,
            "target_columns": spec.target_columns,
            "sensor_columns": spec.sensor_columns,
            "categorical_columns": spec.categorical_columns,
            "operational_columns": spec.operational_columns,
            "available_locally": primary_path.exists(),
            "manifest_entry": entry.model_dump(mode="json") if entry else None,
        }

        if primary_path.exists() and primary_path.is_file():
            df = self.load_dataframe(spec.name, subset=subset, file_path=primary_path)
            info["live_shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
            info["dtypes"] = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
            info["missing_counts"] = {str(col): int(df[col].isna().sum()) for col in df.columns}
            info["sample_rows"] = df.head(3).to_dict(orient="records")
        else:
            info["manual_instructions"] = spec.manual_instructions

        return info
