"""
Satellite imagery download utilities for THERMO-GUARD.

This module provides safe, provider-agnostic download handling.

It does NOT assume a specific satellite provider API.
Provider-specific URLs can be supplied through scene metadata.

The module supports:
    - scene validation
    - download path generation
    - HTTP download
    - timeout handling
    - file-size validation
    - optional SHA-256 checksum validation
    - safe local test downloads
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests


SUPPORTED_SOURCE_IDS = {
    "sentinel_2",
    "sentinel_3",
    "landsat_8",
    "landsat_9",
}


@dataclass(frozen=True)
class DownloadResult:
    """
    Result returned after a download attempt.
    """

    scene_id: str
    source_id: str
    success: bool
    file_path: Optional[str]
    file_size_bytes: int
    sha256: Optional[str]
    error: Optional[str]


def validate_scene_for_download(
    scene_id: str,
    source_id: str,
    download_url: str,
) -> None:
    """
    Validate scene information before attempting a download.
    """

    if not scene_id or not isinstance(scene_id, str):
        raise ValueError(
            "scene_id must be a non-empty string."
        )

    if source_id not in SUPPORTED_SOURCE_IDS:
        raise ValueError(
            f"Unsupported source_id: {source_id}. "
            f"Supported sources: "
            f"{sorted(SUPPORTED_SOURCE_IDS)}"
        )

    if not download_url or not isinstance(
        download_url,
        str,
    ):
        raise ValueError(
            "download_url must be a non-empty string."
        )

    parsed = urlparse(download_url)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            "download_url must use HTTP or HTTPS."
        )

    if not parsed.netloc:
        raise ValueError(
            "download_url must contain a valid host."
        )


def build_download_path(
    output_directory: str | Path,
    source_id: str,
    scene_id: str,
    extension: str = ".dat",
) -> Path:
    """
    Build a deterministic local download path.
    """

    if source_id not in SUPPORTED_SOURCE_IDS:
        raise ValueError(
            f"Unsupported source_id: {source_id}"
        )

    output_directory = Path(output_directory)

    extension = extension.strip()

    if extension and not extension.startswith("."):
        extension = "." + extension

    safe_scene_id = "".join(
        character
        if character.isalnum() or character in {
            "_",
            "-",
            ".",
        }
        else "_"
        for character in scene_id
    )

    source_directory = (
        output_directory / source_id
    )

    source_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return (
        source_directory
        / f"{safe_scene_id}{extension}"
    )


def calculate_sha256(
    file_path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate SHA-256 checksum for a local file.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def download_scene(
    scene_id: str,
    source_id: str,
    download_url: str,
    output_directory: str | Path,
    *,
    extension: str = ".dat",
    timeout_seconds: int = 60,
    expected_sha256: Optional[str] = None,
    min_file_size_bytes: int = 1,
) -> DownloadResult:
    """
    Download a satellite scene from a supplied URL.

    The function is intentionally provider-agnostic.
    """

    validate_scene_for_download(
        scene_id=scene_id,
        source_id=source_id,
        download_url=download_url,
    )

    if timeout_seconds <= 0:
        raise ValueError(
            "timeout_seconds must be > 0."
        )

    if min_file_size_bytes < 0:
        raise ValueError(
            "min_file_size_bytes must be >= 0."
        )

    output_path = build_download_path(
        output_directory=output_directory,
        source_id=source_id,
        scene_id=scene_id,
        extension=extension,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".part"
    )

    try:
        response = requests.get(
            download_url,
            stream=True,
            timeout=timeout_seconds,
        )

        response.raise_for_status()

        with temporary_path.open("wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    file.write(chunk)

        file_size = temporary_path.stat().st_size

        if file_size < min_file_size_bytes:
            temporary_path.unlink(
                missing_ok=True
            )

            return DownloadResult(
                scene_id=scene_id,
                source_id=source_id,
                success=False,
                file_path=None,
                file_size_bytes=file_size,
                sha256=None,
                error=(
                    "Downloaded file is smaller than "
                    "the required minimum size."
                ),
            )

        checksum = calculate_sha256(
            temporary_path
        )

        if expected_sha256 is not None:

            if checksum.lower() != expected_sha256.lower():

                temporary_path.unlink(
                    missing_ok=True
                )

                return DownloadResult(
                    scene_id=scene_id,
                    source_id=source_id,
                    success=False,
                    file_path=None,
                    file_size_bytes=file_size,
                    sha256=checksum,
                    error="SHA-256 checksum mismatch.",
                )

        temporary_path.replace(output_path)

        return DownloadResult(
            scene_id=scene_id,
            source_id=source_id,
            success=True,
            file_path=str(output_path),
            file_size_bytes=file_size,
            sha256=checksum,
            error=None,
        )

    except requests.RequestException as exc:

        temporary_path.unlink(
            missing_ok=True
        )

        return DownloadResult(
            scene_id=scene_id,
            source_id=source_id,
            success=False,
            file_path=None,
            file_size_bytes=0,
            sha256=None,
            error=f"HTTP download failed: {exc}",
        )

    except OSError as exc:

        temporary_path.unlink(
            missing_ok=True
        )

        return DownloadResult(
            scene_id=scene_id,
            source_id=source_id,
            success=False,
            file_path=None,
            file_size_bytes=0,
            sha256=None,
            error=f"File operation failed: {exc}",
        )


def validate_download_result(
    result: DownloadResult,
) -> None:
    """
    Validate a DownloadResult object.
    """

    if not isinstance(
        result,
        DownloadResult,
    ):
        raise TypeError(
            "result must be a DownloadResult."
        )

    if not result.scene_id:
        raise ValueError(
            "Download result has empty scene_id."
        )

    if result.source_id not in SUPPORTED_SOURCE_IDS:
        raise ValueError(
            "Download result contains unsupported source."
        )

    if result.success:

        if not result.file_path:
            raise ValueError(
                "Successful download must have file_path."
            )

        path = Path(result.file_path)

        if not path.exists():
            raise ValueError(
                "Successful download file does not exist."
            )

        actual_size = path.stat().st_size

        if actual_size != result.file_size_bytes:
            raise ValueError(
                "Recorded file size does not match "
                "actual file size."
            )

        if not result.sha256:
            raise ValueError(
                "Successful download must have SHA-256."
            )

    else:

        if result.file_path is not None:
            raise ValueError(
                "Failed download must not contain file_path."
            )

    print("Satellite download result validation: PASS")