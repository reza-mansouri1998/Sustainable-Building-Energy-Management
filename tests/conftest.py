"""Small cloud fixtures; all ingestion tests run without network or real credentials."""

from __future__ import annotations

import gzip
import hashlib
import io
import zipfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from sustainable_building_energy_management.ingestion import (
    building_energy_ingestion as building,
)
from sustainable_building_energy_management.ingestion import (
    cloud_connection as connections,
)

_BACKOFF = connections.CloudConnection._backoff


@pytest.fixture
def real_backoff():
    return _BACKOFF


@pytest.fixture(autouse=True)
def reader_environment(monkeypatch):
    values = {
        "SUPABASE_URL": "https://test.supabase.co",
        "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test",
    }
    monkeypatch.setattr(connections, "_environment", lambda: values.copy())
    monkeypatch.setattr(
        connections.CloudConnection, "_backoff", staticmethod(lambda _: None)
    )
    return values


@pytest.fixture
def fake_cloud():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("manual/issues.yaml", "issues: []")
    files = {
        key: (
            b"Dataset metadata"
            if key.endswith(".md")
            else archive.getvalue()
            if key.endswith(".zip")
            else gzip.compress(
                b"datetime_utc,P\n2023-01-01T00:00:00+00:00,1.25\n", mtime=0
            )
        )
        for key in building.EXPECTED_FILES
    }
    start = datetime(2023, 1, 1, tzinfo=UTC)
    rows = {
        "electricity_prices": [
            {
                "timestamp": (start + timedelta(hours=i)).isoformat(),
                "price_eur_kwh": value,
            }
            for i, value in ((0, -0.1), (1, 0.2), (4, 0.3), (5, 0.4), (8, 0.5))
        ],
        "carbon_intensity": [
            {
                "timestamp": (start + timedelta(minutes=i)).isoformat(),
                "carbon_kg_kwh": value,
            }
            for i, value in ((0, 0.2), (15, 0.3), (60, 0.4))
        ],
    }
    state = SimpleNamespace(
        files=files, rows=rows, calls=[], fault=None
    )

    def handler(request):
        state.calls.append(request)
        if state.fault is not None:
            override = state.fault(request)
            if override is not None:
                return override
        path = request.url.path
        assert "authorization" not in request.headers
        assert request.headers["apikey"] == "sb_publishable_test"
        if path.startswith("/storage/v1/object/list/"):
            import json

            body = json.loads(request.content)
            prefix = body["prefix"]
            prefix = prefix + "/" if prefix else ""
            children = {}
            for key, content in state.files.items():
                if not key.startswith(prefix):
                    continue
                remaining = key[len(prefix) :]
                name = remaining.split("/")[0]
                children[name] = (
                    {"name": name, "id": None}
                    if "/" in remaining
                    else {
                        "name": name,
                        "id": key,
                        "updated_at": "2026-01-01T00:00:00Z",
                        "metadata": {
                            "size": len(content),
                            "eTag": hashlib.md5(content).hexdigest(),
                        },
                    }
                )
            page = sorted(children.values(), key=lambda item: item["name"])
            offset = body["offset"]
            return httpx.Response(200, json=page[offset : offset + body["limit"]])
        if path.startswith("/storage/v1/object/authenticated/honda-data/"):
            key = path.split("/honda-data/", 1)[1]
            content = state.files[key]
            return httpx.Response(
                200,
                content=content,
                headers={
                    "etag": hashlib.md5(content).hexdigest(),
                    "content-length": str(len(content)),
                },
            )
        if path.startswith("/rest/v1/"):
            table = path.rsplit("/", 1)[1]
            observations = state.rows[table]
            for predicate in request.url.params.get_list("timestamp"):
                operator, value = predicate.split(".", 1)
                bound = datetime.fromisoformat(value)
                observations = [
                    row
                    for row in observations
                    if {
                        "gt": datetime.fromisoformat(row["timestamp"]) > bound,
                        "gte": datetime.fromisoformat(row["timestamp"]) >= bound,
                        "lt": datetime.fromisoformat(row["timestamp"]) < bound,
                    }[operator]
                ]
            limit = int(request.url.params["limit"])
            count = len(observations)
            return httpx.Response(
                200,
                json=observations[:limit],
                headers={"content-range": f"0-{min(count, limit) - 1}/{count}"},
            )
        raise AssertionError(f"Unexpected request: {path}")

    state.handler = handler
    state.transport = httpx.MockTransport(handler)
    return state


@pytest.fixture
def cloud(fake_cloud):
    with connections.CloudConnection(
        transport=fake_cloud.transport, max_retries=2
    ) as connection:
        yield connection
