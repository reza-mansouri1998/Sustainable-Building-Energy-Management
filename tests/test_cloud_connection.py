from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from sustainable_building_energy_management.ingestion import cloud_connection as module
from sustainable_building_energy_management.utils.exceptions import (
    DataIngestionError,
    DataValidationError,
    MissingDataError,
)
from sustainable_building_energy_management.utils.logger import stage

TABLE = "/rest/v1/electricity_prices"


def test_defaults_without_env_file_or_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "_environment", lambda: {})

    def handler(request):
        assert str(request.url) == module.DEFAULT_URL + TABLE
        assert request.headers["apikey"] == module.DEFAULT_PUBLISHABLE_KEY
        assert "authorization" not in request.headers
        return httpx.Response(200, json=[])

    with module.CloudConnection(transport=httpx.MockTransport(handler)) as cloud:
        assert cloud.read_json("GET", TABLE)[0] == []


def test_custom_origin_requires_key(reader_environment, cloud, fake_cloud):
    reader_environment.pop("SUPABASE_PUBLISHABLE_KEY")
    with pytest.raises(MissingDataError, match="SUPABASE_PUBLISHABLE_KEY"):
        cloud.read_json("GET", TABLE)
    assert not fake_cloud.calls


@pytest.mark.parametrize(
    "key", ["sb_secret_PRIVATE", "service_role", "eyJhbGciOiJIUzI1NiJ9.admin", "S3_KEY"]
)
def test_administrative_credentials_rejected(
    key, reader_environment, cloud, fake_cloud
):
    reader_environment["SUPABASE_PUBLISHABLE_KEY"] = key
    with pytest.raises(DataValidationError, match="administrative"):
        cloud.read_json("GET", TABLE)
    assert not fake_cloud.calls


@pytest.mark.parametrize(
    "url",
    [
        "http://example.test",
        "https://user:pass@example.test",
        "https://example.test/path",
        "https://example.test?token=PRIVATE",
    ],
)
def test_invalid_origin(url, reader_environment, cloud):
    reader_environment["SUPABASE_URL"] = url
    with pytest.raises(DataValidationError, match="HTTPS project origin"):
        cloud.read_json("GET", TABLE)


def test_dotenv_without_environment_mutation(tmp_path, monkeypatch):
    original = module._environment
    # Recover the real function through its module source rather than touching .env.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sustainable_building_energy_management.ingestion._env_test", module.__file__
    )
    loaded = importlib.util.module_from_spec(spec)
    import sys

    monkeypatch.setitem(sys.modules, spec.name, loaded)
    spec.loader.exec_module(loaded)
    monkeypatch.setattr(loaded, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("INGESTION_TEST_VALUE=from_file\n", encoding="utf-8")
    monkeypatch.setenv("INGESTION_TEST_VALUE", "from_shell")
    assert loaded._environment()["INGESTION_TEST_VALUE"] == "from_shell"
    monkeypatch.delenv("INGESTION_TEST_VALUE")
    assert loaded._environment()["INGESTION_TEST_VALUE"] == "from_file"
    assert module._environment is original


def test_lazy_client_reuse_and_close(cloud, fake_cloud):
    assert not fake_cloud.calls
    client_ids = []
    for _ in range(3):
        cloud.read_json(
            "POST",
            "/storage/v1/object/list/honda-data",
            json={
                "prefix": "",
                "offset": 0,
                "limit": 100,
            },
        )
        client_ids.append(id(cloud._client))
    assert len(fake_cloud.calls) == 3
    assert len(set(client_ids)) == 1
    client = cloud._client
    cloud.close()
    assert client.is_closed
    with pytest.raises(DataIngestionError, match="closed"):
        cloud._configure()


def test_thread_safe_client_initialization(cloud, fake_cloud):
    def read(_):
        cloud.read_json("GET", TABLE, params={"limit": 1})
        return id(cloud._client)

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert len(set(executor.map(read, range(8)))) == 1
    assert len(fake_cloud.calls) == 8


@pytest.mark.parametrize("header", ["Authorization", "ApiKey"])
def test_cannot_override_public_credentials(header, cloud, fake_cloud):
    with pytest.raises(DataValidationError, match="cannot override"):
        cloud.read_json("GET", TABLE, headers={header: "PRIVATE_VALUE"})
    assert not fake_cloud.calls


@pytest.mark.parametrize(
    "status,expected", [(429, 3), (503, 3), (403, 1), (401, 1), (400, 1)]
)
def test_bounded_transient_status_retries(status, expected, cloud, fake_cloud):
    fake_cloud.fault = lambda request: (
        httpx.Response(status, text="PRIVATE_BODY")
        if "/object/list/" in request.url.path
        else None
    )
    with pytest.raises(DataIngestionError) as caught:
        cloud.read_json("POST", "/storage/v1/object/list/honda-data", json={})
    assert sum("/object/list/" in r.url.path for r in fake_cloud.calls) == expected
    assert "PRIVATE" not in str(caught.value)


def test_transport_retries(cloud, fake_cloud):
    def fault(request):
        raise httpx.ConnectError("PRIVATE_NETWORK_DETAIL", request=request)

    fake_cloud.fault = fault
    with pytest.raises(
        DataIngestionError, match="request transport failed"
    ) as caught:
        cloud.read_json("GET", TABLE)
    assert len(fake_cloud.calls) == 3
    assert "PRIVATE" not in str(caught.value)


def test_read_failure_and_stage_logging_are_secret_safe(cloud, fake_cloud, caplog):
    fake_cloud.fault = lambda _: httpx.Response(
        400, text="PRIVATE_PASSWORD PRIVATE_BODY"
    )
    logger = logging.getLogger("ingestion-test")
    with (
        caplog.at_level(logging.INFO),
        pytest.raises(DataIngestionError),
        stage("reader", logger=logger),
    ):
        cloud.read_json("GET", TABLE)
    assert "PRIVATE" not in caplog.text
    assert "FAILED reader" in caplog.text and "traceback=" in caplog.text
    with (
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError),
        stage("external", logger=logger),
    ):
        raise RuntimeError("PRIVATE_ACCESS_TOKEN PRIVATE_BODY")
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize(
    "method,path",
    [
        ("DELETE", TABLE),
        ("POST", TABLE),
        ("GET", "https://evil.test"),
        ("GET", "/rest/v1/other"),
    ],
)
def test_read_only_allowlist(method, path, cloud, fake_cloud):
    with pytest.raises(DataValidationError):
        cloud.read_json(method, path)
    assert not fake_cloud.calls


@pytest.mark.parametrize(
    "key",
    [
        "../secret",
        "/root",
        "a/../../b",
        "C:/secret",
        "a\\b",
        "a//b",
        "a/./b",
        "NUL.txt",
        "a/b.",
        "a/b ",
        "a:b",
        "a/\x00",
    ],
)
def test_unsafe_paths(key, tmp_path):
    with pytest.raises(DataValidationError):
        module.safe_path(tmp_path, key)


def test_atomic_cleanup_preserves_existing_file(tmp_path):
    path = tmp_path / "existing"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError), module.atomic_target(path) as temporary:
        temporary.write_bytes(b"new")
        raise RuntimeError
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.part"))


def test_transport_configuration_errors_are_not_retried(cloud, fake_cloud):
    def fault(request):
        raise httpx.UnsupportedProtocol("PRIVATE_DETAIL", request=request)

    fake_cloud.fault = fault
    with pytest.raises(
        DataIngestionError, match="transport configuration failed"
    ) as caught:
        cloud.read_json("GET", TABLE)
    assert len(fake_cloud.calls) == 1
    assert "PRIVATE" not in str(caught.value)


def test_json_stream_interruption_retries_and_counts_partial_bytes(cloud, fake_cloud):
    calls = 0

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("PRIVATE_DETAIL")

    def fault(request):
        nonlocal calls
        if "/object/list/" in request.url.path:
            calls += 1
            if calls == 1:
                return httpx.Response(200, stream=Interrupted())

    fake_cloud.fault = fault
    before = cloud.metrics.downloaded_bytes
    result, _ = cloud.read_json(
        "POST",
        "/storage/v1/object/list/honda-data",
        json={"prefix": "", "limit": 100, "offset": 0},
    )
    assert len(result) == 3 and calls == 2
    assert cloud.metrics.downloaded_bytes - before == (
        len(b"partial") + len(httpx.Response(200, json=result).content)
    )


def test_jittered_exponential_backoff(monkeypatch, real_backoff):
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setattr(module.random, "uniform", lambda low, high: 0.1)
    for attempt in (0, 1, 2, 8):
        real_backoff(attempt)
    assert delays == [0.6, 1.1, 2.1, 8.1]
