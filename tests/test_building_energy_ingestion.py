from __future__ import annotations

import gzip
import json

import httpx
import pytest

from sustainable_building_energy_management.ingestion import (
    building_energy_ingestion as building,
)
from sustainable_building_energy_management.utils.exceptions import (
    DataIngestionError,
    DataValidationError,
    MissingDataError,
)

KEY = "measurements/site_conditions/weather.csv.gz"


def test_recursive_storage_pagination(cloud, fake_cloud):
    result = building.list_storage_files(cloud, page_size=2)
    assert set(result) == building.EXPECTED_FILES
    calls = [r for r in fake_cloud.calls if "/object/list/" in r.url.path]
    assert any(json.loads(r.content)["offset"] > 0 for r in calls)
    assert any(json.loads(r.content)["prefix"] == "validation/H1.Z20" for r in calls)


def test_all_files_selective_loading_and_offline_cache(cloud, fake_cloud, tmp_path):
    paths = building.retrieve_building_energy_data(
        connection=cloud, cache_dir=tmp_path, workers=3
    )
    assert len(paths) == len(building.EXPECTED_FILES) == 34
    assert all(
        path.read_bytes() == fake_cloud.files[key] for key, path in paths.items()
    )
    assert cloud.metrics.files_retrieved == 34
    before = len(fake_cloud.calls)
    building.retrieve_building_energy_data(connection=cloud, cache_dir=tmp_path)
    assert len(fake_cloud.calls) == before
    assert cloud.metrics.cache_hits == 34
    # No cloud credentials or authentication needed for a valid cache.
    with building.CloudConnection(transport=fake_cloud.transport) as offline:
        building.retrieve_building_energy_data(connection=offline, cache_dir=tmp_path)
        assert offline._client is None


def test_selected_category_and_single_csv(cloud, fake_cloud, tmp_path):
    paths = building.retrieve_building_energy_data(
        ["site_conditions"], connection=cloud, cache_dir=tmp_path
    )
    assert len(paths) == 2 and all("/site_conditions/" in key for key in paths)
    before = len(fake_cloud.calls)
    frame = building.load_building_energy_file(
        KEY, columns=["P"], connection=cloud, cache_dir=tmp_path
    )
    assert frame.to_dict(as_series=False) == {"P": [1.25]}
    assert len(fake_cloud.calls) == before


def test_full_inventory_satisfies_single_file_without_cloud(
    cloud, fake_cloud, tmp_path
):
    building.retrieve_building_energy_data(connection=cloud, cache_dir=tmp_path)
    before = len(fake_cloud.calls)
    assert (
        building.load_building_energy_file(
            KEY, connection=cloud, cache_dir=tmp_path
        ).height
        == 1
    )
    assert len(fake_cloud.calls) == before


def test_cached_category_scopes_can_be_combined(cloud, fake_cloud, tmp_path):
    options = {"connection": cloud, "cache_dir": tmp_path}
    building.retrieve_building_energy_data("site_conditions", **options)
    building.retrieve_building_energy_data(
        ["office_lobby", "office_electricity"], **options
    )
    before = len(fake_cloud.calls)
    paths = building.retrieve_building_energy_data(
        ["site_conditions", "office_lobby"], **options
    )
    assert len(paths) == 5 and len(fake_cloud.calls) == before


def test_refresh_expiry_and_corruption(cloud, fake_cloud, tmp_path):
    options = {"connection": cloud, "cache_dir": tmp_path}
    paths = building.retrieve_building_energy_data("site_conditions", **options)
    before = cloud.metrics.files_retrieved
    building.retrieve_building_energy_data("site_conditions", max_age=0, **options)
    assert cloud.metrics.files_retrieved == before  # Re-list, but do not re-download.
    paths[KEY].write_bytes(b"corrupted")
    building.retrieve_building_energy_data("site_conditions", **options)
    assert cloud.metrics.files_retrieved == before + 1
    assert paths[KEY].read_bytes() == fake_cloud.files[KEY]
    building.retrieve_building_energy_data("site_conditions", refresh=True, **options)
    assert cloud.metrics.files_retrieved == before + 3


def test_changed_source_metadata_retrieves_changed_object(cloud, fake_cloud, tmp_path):
    options = {"connection": cloud, "cache_dir": tmp_path}
    paths = building.retrieve_building_energy_data("site_conditions", **options)
    fake_cloud.files[KEY] = gzip.compress(b"datetime_utc,P\n2023-01-01T00:00:00Z,4\n")
    building.retrieve_building_energy_data("site_conditions", max_age=0, **options)
    assert paths[KEY].read_bytes() == fake_cloud.files[KEY]
    assert cloud.metrics.files_retrieved == 3


def test_corrupted_source_archive_rejected_despite_matching_checksum(
    cloud, fake_cloud, tmp_path
):
    fake_cloud.files[KEY] = b"corrupted source gzip"
    with pytest.raises(DataValidationError, match="integrity validation"):
        building.retrieve_building_energy_data(
            "site_conditions", connection=cloud, cache_dir=tmp_path
        )
    assert not (tmp_path / KEY).exists()
    assert not list(tmp_path.rglob("*.part"))


def test_missing_expected_file(cloud, fake_cloud, tmp_path):
    fake_cloud.files.pop(KEY)
    with pytest.raises(MissingDataError, match="inventory is incomplete"):
        building.retrieve_building_energy_data(
            "site_conditions", connection=cloud, cache_dir=tmp_path
        )
    assert not list(tmp_path.rglob("*.gz"))


@pytest.mark.parametrize("mode", ["truncated", "checksum", "http", "interrupted"])
def test_failed_download_is_atomic(mode, cloud, fake_cloud, tmp_path):
    options = {"connection": cloud, "cache_dir": tmp_path, "workers": 1}
    paths = building.retrieve_building_energy_data("site_conditions", **options)
    original = paths[KEY].read_bytes()

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("PRIVATE_BODY")

    def fault(request):
        if request.url.path.endswith("/weather.csv.gz"):
            if mode == "http":
                return httpx.Response(403, text="PRIVATE_BODY")
            if mode == "interrupted":
                return httpx.Response(200, stream=Interrupted())
            payload = original[:-1] if mode == "truncated" else b"x" * len(original)
            return httpx.Response(200, content=payload)

    fake_cloud.fault = fault
    with pytest.raises((DataIngestionError, DataValidationError)) as caught:
        building.retrieve_building_energy_data(
            "site_conditions", refresh=True, **options
        )
    assert paths[KEY].read_bytes() == original
    assert not list(tmp_path.rglob("*.part"))
    assert "PRIVATE_BODY" not in str(caught.value)


def test_interrupted_download_recovers(cloud, fake_cloud, tmp_path):
    calls = 0

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadError("PRIVATE")
            yield b""

    def fault(request):
        nonlocal calls
        if request.url.path.endswith("/weather.csv.gz"):
            calls += 1
            if calls == 1:
                return httpx.Response(200, stream=Interrupted())

    fake_cloud.fault = fault
    paths = building.retrieve_building_energy_data(
        "site_conditions", connection=cloud, cache_dir=tmp_path
    )
    assert calls == 2 and paths[KEY].read_bytes() == fake_cloud.files[KEY]


@pytest.mark.parametrize("payload", [b"bad gzip", b"bad zip"])
def test_archive_validation_without_source_checksum(payload, tmp_path):
    key = "test.gz" if b"gzip" in payload else "test.zip"
    path = tmp_path / key
    path.write_bytes(payload)
    with pytest.raises(DataValidationError, match="integrity validation"):
        building._validate_archive(path, key)


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "../secret", "id": "file"},
        {"name": "C:secret", "id": "file"},
        {"name": "folder/secret", "id": None},
    ],
)
def test_listing_rejects_unsafe_paths(entry, cloud, fake_cloud):
    fake_cloud.fault = lambda request: (
        httpx.Response(200, json=[entry])
        if "/object/list/" in request.url.path
        else None
    )
    with pytest.raises(DataValidationError):
        building.list_storage_files(cloud)


def test_listing_rejects_repeated_pages(cloud, fake_cloud):
    fake_cloud.fault = lambda request: (
        httpx.Response(200, json=[{"name": "file", "id": "file"}])
        if "/object/list/" in request.url.path
        else None
    )
    with pytest.raises(DataValidationError, match="repeated"):
        building.list_storage_files(cloud, page_size=1)


def test_bounded_download_concurrency(cloud, fake_cloud, tmp_path, monkeypatch):
    import threading
    import time

    original = building._download
    lock = threading.Lock()
    active = peak = 0

    def measured(*args):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.01)
            return original(*args)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(building, "_download", measured)
    building.retrieve_building_energy_data(
        connection=cloud, cache_dir=tmp_path, workers=2
    )
    assert 1 < peak <= 2


@pytest.mark.parametrize("categories", [[], ["unknown"]])
def test_unknown_or_empty_selection(categories, cloud, tmp_path):
    with pytest.raises(ValueError):
        building.retrieve_building_energy_data(
            categories, connection=cloud, cache_dir=tmp_path
        )
