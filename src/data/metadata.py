"""Dataset metadata models and manifest persistence for NeuroTwin-AI."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.utils.config import PathConfig
from src.utils.logging_config import get_logger

logger = get_logger("data.metadata")

DatasetStatus = Literal[
    "acquired",
    "manual_required",
    "download_failed",
    "validated",
    "preprocessed",
    "featurized",
    "corrupted",
]


class DatasetManifestEntry(BaseModel):
    """Schema for an individual dataset entry in the NeuroTwin-AI manifest."""

    dataset_name: str
    display_name: str = ""
    source: str
    official_url: str = ""
    license: str = ""
    version_or_acquired_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    file_path: str
    file_checksum_sha256: str | None = None
    file_format: str
    file_size_bytes: int | None = None
    num_records: int | None = None
    num_columns: int | None = None
    columns: list[str] = Field(default_factory=list)
    status: DatasetStatus = "acquired"
    notes: str = ""
    extra_files: list[str] = Field(default_factory=list)


class DatasetManifest(BaseModel):
    """Top-level manifest tracking all registered datasets."""

    schema_version: str = "1.0.0"
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    datasets: dict[str, DatasetManifestEntry] = Field(default_factory=dict)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file deterministically."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Cannot compute checksum; file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class MetadataStore:
    """Manages reading and writing dataset manifests under data/metadata/."""

    def __init__(self, metadata_dir: Path | None = None) -> None:
        self.metadata_dir = metadata_dir or PathConfig().data_metadata
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.metadata_dir / "dataset_manifest.json"

    def load_manifest(self) -> DatasetManifest:
        """Load the dataset manifest, returning an empty manifest if none exists."""
        if not self.manifest_path.exists():
            return DatasetManifest()
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return DatasetManifest(**raw)

    def save_manifest(self, manifest: DatasetManifest) -> Path:
        """Persist the dataset manifest atomically with indentation."""
        manifest.updated_at = datetime.now(timezone.utc).isoformat()
        tmp_path = self.manifest_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest.model_dump(mode="json"), handle, indent=2)
        tmp_path.replace(self.manifest_path)
        logger.info("Updated dataset manifest at %s", self.manifest_path)
        return self.manifest_path

    def upsert_entry(self, entry: DatasetManifestEntry) -> DatasetManifest:
        """Insert or update a single dataset entry and persist."""
        manifest = self.load_manifest()
        manifest.datasets[entry.dataset_name] = entry
        self.save_manifest(manifest)
        return manifest

    def get_entry(self, dataset_name: str) -> DatasetManifestEntry | None:
        """Retrieve a manifest entry by dataset name."""
        manifest = self.load_manifest()
        return manifest.datasets.get(dataset_name)

    def write_dataset_metadata_file(self, entry: DatasetManifestEntry) -> Path:
        """Write an individual per-dataset metadata JSON file."""
        target = self.metadata_dir / f"{entry.dataset_name}_metadata.json"
        with target.open("w", encoding="utf-8") as handle:
            json.dump(entry.model_dump(mode="json"), handle, indent=2)
        return target
