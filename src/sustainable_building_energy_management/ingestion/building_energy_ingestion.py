"""Retrieve Honda source files unchanged; load individual CSVs on demand."""

from __future__ import annotations

import gzip
import hashlib
import math
import re
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

import polars as pl

from ..utils.exceptions import DataValidationError, MissingDataError
from ..utils.logger import get_logger
from .cloud_connection import (
    DEFAULT_CACHE,
    DEFAULT_MAX_AGE,
    CloudConnection,
    _StreamInterrupted,
    atomic_target,
    connection_scope,
    file_sha256,
    fresh,
    read_manifest,
    safe_path,
    write_manifest,
)

LOG = get_logger(__name__, channel="etl")
BUCKET = "honda-data"
# Frozen filenames from scripts/upload_datasets.py and the local source inventory.
_METERS = {
    "central_heating": "H1.W11",
    "office_cooling": "H2.K21",
    "office_electricity": "H2.T.Z30",
    "office_lobby": "H2.T.Z32",
    "office_solar_pv": "H2.Z311",
    "office_ventilation": "H2.T.Z31",
}
CATEGORIES = (*_METERS, "site_conditions")
EXPECTED_FILES = (
    {
        f"measurements/{category}/{meter}.{suffix}.csv.gz"
        for category, meter in _METERS.items()
        for suffix in (
            "P_corrected_resampled_15min",
            "P_raw",
            "W_corrected_resampled_15min",
        )
    }
    | {
        f"measurements/{category}/{_METERS[category]}.{suffix}_raw.csv.gz"
        for category in ("central_heating", "office_cooling")
        for suffix in ("qv", "Tdiff")
    }
    | {
        "measurements/site_conditions/weather.csv.gz",
        "measurements/site_conditions/electricity_P.csv.gz",
        "metadata/README.md",
        "metadata/issues.zip",
    }
    | {
        f"validation/{meter}/{meter}.P_corrected_resampled_15min.csv.gz"
        for meter in (
            "H1.Z20",
            "H1.Z310",
            "H2.Z351",
            "H2.Z361",
            "H3.Z312",
            "V.Z81",
            "V.Z82",
            "V.Z84",
        )
    }
)


def list_storage_files(
    connection: CloudConnection, prefix: str = "", *, page_size: int = 1000
) -> dict[str, dict[str, Any]]:
    """Recursively list files with sorted, offset-paginated directory requests."""
    if not 1 <= page_size <= 1000:
        raise ValueError("page_size must be between 1 and 1000")
    if prefix:
        safe_path(Path("."), prefix)
    files: dict[str, dict[str, Any]] = {}
    pending = [prefix]
    visited: set[str] = set()
    while pending:
        directory = pending.pop()
        if directory in visited:
            raise DataValidationError("Repeated Storage directory")
        visited.add(directory)
        offset = 0
        seen: set[str] = set()
        while True:
            page, _ = connection.read_json(
                "POST",
                f"/storage/v1/object/list/{BUCKET}",
                json={
                    "prefix": directory,
                    "limit": page_size,
                    "offset": offset,
                    "sortBy": {"column": "name", "order": "asc"},
                },
            )
            if not isinstance(page, list):
                raise DataValidationError("Storage listing must return a list")
            for item in page:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise DataValidationError("Storage listing has an invalid entry")
                name = item["name"]
                if "/" in name or name in seen:
                    raise DataValidationError(
                        "Storage listing contains repeated or invalid names"
                    )
                seen.add(name)
                key = f"{directory}/{name}" if directory else name
                safe_path(Path("."), key)
                if name == ".emptyFolderPlaceholder":
                    continue
                if item.get("id") is None:
                    pending.append(key)
                else:
                    files[key] = item
            if len(page) < page_size:
                break
            offset += len(page)
    return files


def _signature(item: dict[str, Any]) -> dict[str, Any]:
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise DataValidationError("Storage object metadata is invalid")
    size = metadata.get("size", metadata.get("contentLength"))
    if type(size) is not int or size <= 0:
        raise DataValidationError("Storage object has missing or invalid size metadata")
    return {
        "id": item.get("id"),
        "updated_at": item.get("updated_at"),
        "size": size,
        "etag": metadata.get("eTag", metadata.get("etag")),
        "sha256": metadata.get("sha256"),
    }


def _valid_file(path: Path, entry: Any) -> bool:
    try:
        return (
            isinstance(entry, dict)
            and path.is_file()
            and path.stat().st_size == entry["size"]
            and file_sha256(path) == entry["sha256"]
        )
    except (OSError, KeyError, TypeError):
        return False


def _validate_archive(path: Path, key: str) -> None:
    """Check archive CRCs without creating decompressed copies on disk."""
    try:
        if key.endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                while stream.read(1024 * 1024):
                    pass
        elif key.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError
    except (OSError, EOFError, ValueError, zipfile.BadZipFile):
        raise DataValidationError(
            "Downloaded Honda archive failed integrity validation"
        ) from None


def _download(
    connection: CloudConnection, cache: Path, key: str, signature: dict[str, Any]
) -> dict[str, Any]:
    destination = safe_path(cache, key)
    # Restart interrupted transfers into a fresh temporary file, never append.
    for attempt in range(connection._max_retries + 1):
        try:
            with atomic_target(destination) as temporary:
                sha = hashlib.sha256()
                md5 = hashlib.md5(usedforsecurity=False)
                size = 0
                with (
                    connection.stream(
                        "GET",
                        f"/storage/v1/object/authenticated/{BUCKET}/{quote(key, safe='/')}",
                    ) as response,
                    temporary.open("wb") as stream,
                ):
                    for chunk in connection.iter_bytes(response):
                        size += len(chunk)
                        if size > signature["size"]:
                            raise DataValidationError(
                                "Honda download exceeds source size"
                            )
                        sha.update(chunk)
                        md5.update(chunk)
                        stream.write(chunk)
                    length = response.headers.get("content-length")
                    if length is not None and length != str(size):
                        raise DataValidationError("Honda HTTP response length mismatch")
                    response_etag = response.headers.get("etag", "").strip('"')
                if size != signature["size"]:
                    raise DataValidationError("Honda download is incomplete")
                etag = str(signature.get("etag") or "").strip('"')
                if etag and response_etag and etag != response_etag:
                    raise DataValidationError(
                        "Honda object changed during retrieval; refresh listing"
                    )
                sha256, md5_value = sha.hexdigest(), md5.hexdigest()
                for digest in (etag, response_etag):
                    if (
                        re.fullmatch(r"[0-9a-fA-F]{32}", digest)
                        and md5_value != digest.lower()
                    ):
                        raise DataValidationError(
                            "Honda download failed source MD5 verification"
                        )
                if signature.get("sha256") and sha256 != signature["sha256"]:
                    raise DataValidationError(
                        "Honda download failed source SHA-256 verification"
                    )
                # A matching transport checksum can still describe a malformed
                # source archive. Check CRCs once per download, streaming to
                # memory-sized chunks; keep the compressed file unchanged.
                _validate_archive(temporary, key)
                entry = {"size": size, "sha256": sha256, "source": signature}
            connection.metrics.add(files_retrieved=1)
            return entry
        except _StreamInterrupted:
            if attempt == connection._max_retries:
                raise
            connection._backoff(attempt)
    raise AssertionError("Unreachable")


def retrieve_building_energy_data(
    categories: Iterable[str] | None = None,
    *,
    connection: CloudConnection | None = None,
    cache_dir: Path | str | None = None,
    refresh: bool = False,
    max_age: float = DEFAULT_MAX_AGE,
    workers: int = 4,
) -> dict[str, Path]:
    """Cache all Honda files, or only the selected measurement categories.

    None includes measurements, metadata and validation. Fresh manifests are
    checked against local SHA-256 hashes without network access. Expired ones
    re-list Storage and reuse byte-identical objects. refresh forces downloads.
    New cloud files are accepted; the original historical files are required.
    """
    if not math.isfinite(max_age) or max_age < 0 or not 1 <= workers <= 8:
        raise ValueError("max_age must be nonnegative and workers between 1 and 8")
    selected = (
        None
        if categories is None
        else sorted(set([categories] if isinstance(categories, str) else categories))
    )
    if selected is not None and (not selected or set(selected) - set(CATEGORIES)):
        raise ValueError("Select at least one known Honda measurement category")
    prefixes = [""] if selected is None else [f"measurements/{c}" for c in selected]
    scope = "all" if selected is None else ",".join(selected)
    expected = {
        k
        for k in EXPECTED_FILES
        if any(not p or k.startswith(p + "/") for p in prefixes)
    }
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE / "honda"
    manifest_path = safe_path(cache, "manifest.json")
    with connection_scope(connection) as cloud:
        manifest = read_manifest(manifest_path)
        if manifest.get("source") != cloud.source:
            manifest = {}
        entries = manifest.get("files", {})
        scopes = manifest.get("scopes", {})
        if not isinstance(entries, dict) or not isinstance(scopes, dict):
            entries, scopes = {}, {}
        inventory = scopes.get(scope, {})
        if not isinstance(inventory, dict):
            inventory = {}
        if selected is not None and not refresh:
            # A fresh complete inventory, or fresh overlapping category
            # inventories, also satisfies a narrower notebook request.
            covered: set[str] = set()
            cached_keys: set[str] = set()
            checked_times = []
            for name, candidate in scopes.items():
                if not isinstance(name, str) or not isinstance(candidate, dict):
                    continue
                candidate_keys = candidate.get("keys")
                if (
                    not fresh(candidate.get("checked_at"), max_age)
                    or not isinstance(candidate_keys, list)
                    or not all(isinstance(k, str) for k in candidate_keys)
                ):
                    continue
                overlap = set(selected) & (
                    set(CATEGORIES) if name == "all" else set(name.split(","))
                )
                if overlap:
                    covered.update(overlap)
                    cached_keys.update(
                        k
                        for k in candidate_keys
                        if any(
                            k.startswith(f"measurements/{category}/")
                            for category in overlap
                        )
                    )
                    checked_times.append(candidate["checked_at"])
            if covered == set(selected):
                inventory = {
                    "keys": sorted(cached_keys),
                    "checked_at": min(checked_times),
                }
        keys = inventory.get("keys", [])
        if (
            not refresh
            and isinstance(keys, list)
            and all(isinstance(k, str) for k in keys)
            and expected.issubset(keys)
            and fresh(inventory.get("checked_at"), max_age)
            and all(
                isinstance(k, str) and _valid_file(safe_path(cache, k), entries.get(k))
                for k in keys
            )
        ):
            cloud.metrics.add(cache_hits=len(keys))
            return {key: safe_path(cache, key) for key in keys}
        objects: dict[str, dict[str, Any]] = {}
        for prefix in prefixes:
            objects.update(list_storage_files(cloud, prefix))
        if not expected.issubset(objects):
            raise MissingDataError(
                f"Honda inventory is incomplete: {len(expected - objects.keys())} required files missing"
            )
        jobs = []
        for key, item in sorted(objects.items()):
            if key.split("/")[0] not in {
                "measurements",
                "metadata",
                "validation",
            } or not (
                key.endswith(".csv.gz")
                or key in {"metadata/README.md", "metadata/issues.zip"}
            ):
                raise DataValidationError("Unexpected Honda dataset object")
            signature = _signature(item)
            entry = entries.get(key)
            if (
                not refresh
                and _valid_file(safe_path(cache, key), entry)
                and entry.get("source") == signature
            ):
                cloud.metrics.add(cache_hits=1)
            else:
                jobs.append((key, signature))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                (key, executor.submit(_download, cloud, cache, key, signature))
                for key, signature in jobs
            ]
            try:
                for key, future in futures:
                    entries[key] = future.result()
            except Exception:
                for _, future in futures:
                    future.cancel()
                raise
        keys = sorted(objects)
        scopes[scope] = {"checked_at": time.time(), "keys": keys}
        write_manifest(
            manifest_path,
            {"version": 1, "source": cloud.source, "files": entries, "scopes": scopes},
        )
        LOG.info("Honda source files available: %d", len(keys))
        return {key: safe_path(cache, key) for key in keys}


def load_building_energy_file(
    key: str, *, columns: list[str] | None = None, **kwargs: Any
) -> pl.DataFrame:
    """Load one raw CSV into Polars without cleaning or changing timestamps.

    Retrieval caches only the containing measurement category; metadata and
    validation CSVs use the complete inventory. kwargs are retrieval options.
    """
    safe_path(Path("."), key)
    if not key.endswith(".csv.gz") or key not in EXPECTED_FILES:
        raise ValueError("Select an original Honda CSV filename")
    parts = key.split("/")
    categories = [parts[1]] if parts[0] == "measurements" else None
    paths = retrieve_building_energy_data(categories, **kwargs)
    try:
        return pl.read_csv(paths[key], columns=columns, try_parse_dates=False)
    except pl.exceptions.PolarsError:
        raise DataValidationError(
            "Honda CSV cannot be read with the requested columns"
        ) from None
