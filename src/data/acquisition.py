"""Reproducible dataset acquisition pipeline with integrity verification and manual fallback."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import requests

from src.data.dataset_registry import DatasetRegistry
from src.data.metadata import DatasetManifestEntry, compute_sha256
from src.utils.config import PathConfig
from src.utils.logging_config import get_logger

logger = get_logger("data.acquisition")


class DatasetAcquisitionError(RuntimeError):
    """Raised when automatic dataset acquisition fails and cannot be recovered."""


class DatasetAcquirer:
    """Downloads, verifies, extracts, and registers datasets without overwriting raw originals."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        registry: DatasetRegistry | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.registry = registry or DatasetRegistry(self.paths)
        self.timeout_seconds = timeout_seconds

    def acquire(
        self,
        dataset_name: str,
        force: bool = False,
        manual_file: Path | None = None,
    ) -> DatasetManifestEntry:
        """Acquire a dataset via local cache, manual placement, or official download URL."""
        spec = self.registry.get_spec(dataset_name)
        raw_dir = self.paths.data_raw / spec.raw_subdir
        raw_dir.mkdir(parents=True, exist_ok=True)
        primary_path = raw_dir / spec.primary_file

        if manual_file is not None:
            return self._ingest_manual_path(spec.name, manual_file, raw_dir, force=force)

        if primary_path.exists() and not force:
            logger.info("Dataset '%s' already present at %s; skipping download.", spec.name, primary_path)
            return self.registry.register_dataset(spec.name, file_path=primary_path, status="acquired")

        candidate_urls = [u for u in [spec.download_url, *spec.fallback_urls] if u]
        if not candidate_urls and not (spec.mirror_base_url and spec.mirror_files):
            raise DatasetAcquisitionError(
                f"No download URL configured for '{spec.name}'. {spec.manual_instructions}"
            )

        errors: list[str] = []
        for url in candidate_urls:
            try:
                downloaded = self._download_url(url, raw_dir, spec.archive_type, spec.primary_file)
                if spec.expected_sha256 and downloaded.is_file():
                    actual_sha = compute_sha256(downloaded)
                    if actual_sha.lower() != spec.expected_sha256.lower():
                        raise DatasetAcquisitionError(
                            f"Checksum mismatch for {downloaded}: expected {spec.expected_sha256}, got {actual_sha}"
                        )
                return self.registry.register_dataset(
                    spec.name,
                    file_path=primary_path if primary_path.exists() else downloaded,
                    status="acquired",
                    notes=f"Downloaded from {url}",
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"Failed downloading {spec.name} from {url}: {exc}"
                logger.warning(msg)
                errors.append(msg)

        if spec.mirror_base_url and spec.mirror_files:
            try:
                self._download_mirror_files(spec.mirror_base_url, spec.mirror_files, raw_dir)
                return self.registry.register_dataset(
                    spec.name,
                    file_path=primary_path,
                    status="acquired",
                    notes=f"Downloaded {len(spec.mirror_files)} files from documented mirror {spec.mirror_base_url}",
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"Failed downloading {spec.name} from mirror {spec.mirror_base_url}: {exc}"
                logger.warning(msg)
                errors.append(msg)

        # Register failure explicitly rather than silently skipping
        self.registry.register_dataset(
            spec.name,
            file_path=primary_path,
            status="download_failed",
            notes=" | ".join(errors) + f" | Manual fallback: {spec.manual_instructions}",
        )
        raise DatasetAcquisitionError(
            f"All download attempts failed for '{spec.name}': {'; '.join(errors)}. "
            f"Manual placement instructions: {spec.manual_instructions}"
        )

    def _ingest_manual_path(
        self,
        dataset_name: str,
        manual_file: Path,
        raw_dir: Path,
        force: bool = False,
    ) -> DatasetManifestEntry:
        """Validate and copy/extract a manually supplied file or archive into data/raw."""
        if not manual_file.exists():
            raise FileNotFoundError(f"Manual dataset path does not exist: {manual_file}")

        spec = self.registry.get_spec(dataset_name)
        if manual_file.suffix.lower() == ".zip":
            self._extract_zip(manual_file, raw_dir)
            target = raw_dir / spec.primary_file
        else:
            target = raw_dir / manual_file.name
            if target.exists() and not force:
                logger.info("Manual file %s already exists in raw dir; preserving.", target)
            else:
                shutil.copy2(manual_file, target)

        return self.registry.register_dataset(
            dataset_name,
            file_path=target if target.exists() else raw_dir / spec.primary_file,
            status="acquired",
            notes=f"Ingested manually from {manual_file}",
        )

    def _download_url(
        self,
        url: str,
        raw_dir: Path,
        archive_type: str | None,
        primary_file: str,
    ) -> Path:
        """Stream a remote file to disk safely and extract archives if configured."""
        logger.info("Downloading %s ...", url)
        response = requests.get(
            url,
            stream=True,
            timeout=self.timeout_seconds,
            headers={"User-Agent": "NeuroTwin-AI/0.1 (Predictive Maintenance Research)"},
        )
        response.raise_for_status()

        if archive_type == "zip":
            archive_path = raw_dir / "downloaded_archive.zip"
            tmp_path = raw_dir / "downloaded_archive.zip.part"
            self._stream_to_file(response, tmp_path)
            tmp_path.replace(archive_path)
            if not zipfile.is_zipfile(archive_path):
                archive_path.unlink(missing_ok=True)
                raise DatasetAcquisitionError(f"Downloaded file from {url} is not a valid ZIP archive.")
            self._extract_zip(archive_path, raw_dir)
            target = raw_dir / primary_file
            if not target.exists():
                # Handle nested folder inside zip (e.g., CMAPSSData/train_FD001.txt)
                matches = list(raw_dir.rglob(primary_file))
                if matches:
                    for item in matches[0].parent.iterdir():
                        dest = raw_dir / item.name
                        if not dest.exists():
                            shutil.move(str(item), str(dest))
            return target if target.exists() else archive_path

        dest_path = raw_dir / primary_file
        tmp_path = raw_dir / f"{primary_file}.part"
        self._stream_to_file(response, tmp_path)
        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise DatasetAcquisitionError(f"Downloaded file from {url} is empty (0 bytes).")
        tmp_path.replace(dest_path)
        return dest_path

    def _download_mirror_files(
        self,
        base_url: str,
        files: list[str],
        raw_dir: Path,
    ) -> None:
        """Download individual files from a documented mirror base URL."""
        base = base_url.rstrip("/") + "/"
        for fname in files:
            dest = raw_dir / fname
            if dest.exists() and dest.stat().st_size > 0:
                logger.info("Preserving existing mirror file %s", dest)
                continue
            url = base + fname
            logger.info("Downloading mirror file %s ...", url)
            resp = requests.get(
                url,
                stream=True,
                timeout=self.timeout_seconds,
                headers={"User-Agent": "NeuroTwin-AI/0.1"},
            )
            resp.raise_for_status()
            tmp = raw_dir / f"{fname}.part"
            self._stream_to_file(resp, tmp)
            if tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                raise DatasetAcquisitionError(f"Mirror file {url} was empty (0 bytes).")
            tmp.replace(dest)

    @staticmethod
    def _stream_to_file(response: requests.Response, destination: Path) -> None:
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)

    @staticmethod
    def _extract_zip(zip_path: Path, destination_dir: Path) -> None:
        """Safely extract a ZIP archive preventing path traversal."""
        dest_root = destination_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = (dest_root / member.filename).resolve()
                if not str(member_path).startswith(str(dest_root)):
                    raise DatasetAcquisitionError(f"Unsafe path in archive: {member.filename}")
            zf.extractall(dest_root)
