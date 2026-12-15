from __future__ import annotations

from datetime import UTC, datetime

import httpx
import polars as pl
import pytest

from sustainable_building_energy_management.ingestion import (
    energy_market_ingestion as market,
)
from sustainable_building_energy_management.utils.exceptions import (
    DataValidationError,
    MissingDataError,
)


def test_keyset_pagination_preserves_negative_prices_and_utc(
    cloud, fake_cloud, tmp_path
):
    frame = market.load_electricity_prices(
        connection=cloud, cache_dir=tmp_path, page_size=2
    )
    assert frame.height == 5
    assert frame["price_eur_kwh"][0] == -0.1
    assert frame["timestamp"][0] == datetime(2023, 1, 1, tzinfo=UTC)
    assert frame.schema["timestamp"] == pl.Datetime("us", "UTC")
    calls = [r for r in fake_cloud.calls if "/rest/v1/" in r.url.path]
    assert len(calls) == 4
    assert calls[1].url.params["timestamp"].startswith("gt.")
    assert all(r.url.params["select"] == "timestamp,price_eur_kwh" for r in calls)
    assert all("offset" not in r.url.params for r in calls)
    assert cloud.metrics.records_retrieved == 5


def test_carbon_preserves_microseconds_and_units(cloud, fake_cloud, tmp_path):
    fake_cloud.rows["carbon_intensity"][0]["timestamp"] = (
        "2023-01-01T00:00:00.123456+00:00"
    )
    frame = market.load_carbon_intensity(
        connection=cloud, cache_dir=tmp_path, page_size=1
    )
    assert frame["timestamp"][0].microsecond == 123456
    assert frame["carbon_kg_kwh"].to_list() == [0.2, 0.3, 0.4]


def test_filtered_cache_independent_of_full_cache(cloud, fake_cloud, tmp_path):
    options = {"connection": cloud, "cache_dir": tmp_path}
    full = market.load_electricity_prices(**options)
    filtered = market.load_electricity_prices(
        start="2023-01-01T02:00:00+01:00", end="2023-01-01T05:00:00Z", **options
    )
    assert full.height == 5 and filtered.height == 2
    assert filtered["timestamp"][0].hour == 1
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    before = len(fake_cloud.calls)
    cached = market.load_electricity_prices(**options)
    assert cached.equals(full) and len(fake_cloud.calls) == before


def test_no_authentication_for_valid_cache_and_repair_corruption(
    cloud, fake_cloud, tmp_path
):
    options = {"connection": cloud, "cache_dir": tmp_path}
    expected = market.load_electricity_prices(**options)
    with market.CloudConnection(transport=fake_cloud.transport) as offline:
        assert market.load_electricity_prices(
            connection=offline, cache_dir=tmp_path
        ).equals(expected)
        assert offline._client is None
    path = next(tmp_path.glob("*.parquet"))
    path.write_bytes(b"corrupt")
    assert market.load_electricity_prices(**options).equals(expected)
    before = cloud.metrics.records_retrieved
    market.load_electricity_prices(refresh=True, **options)
    assert cloud.metrics.records_retrieved == before + 5


def test_both_tables_share_connection(cloud, fake_cloud, tmp_path):
    frames = market.load_energy_market_data(connection=cloud, cache_dir=tmp_path)
    assert {key: frame.height for key, frame in frames.items()} == {
        "electricity_prices": 5,
        "carbon_intensity": 3,
    }
    assert all(not request.url.path.startswith("/auth/") for request in fake_cloud.calls)


@pytest.mark.parametrize(
    "column,value",
    [
        ("price_eur_kwh", None),
        ("price_eur_kwh", "bad"),
        ("price_eur_kwh", True),
        ("timestamp", None),
        ("timestamp", "2023-01-01T00:00:00"),
        ("timestamp", "PRIVATE_INVALID_TIMESTAMP"),
    ],
)
def test_bad_schema_is_not_cached(column, value, cloud, fake_cloud, tmp_path):
    fake_cloud.rows["electricity_prices"][0][column] = value
    # Return unsliced rows so malformed source timestamps reach validation.
    fake_cloud.fault = lambda request: (
        httpx.Response(
            200,
            json=fake_cloud.rows["electricity_prices"],
            headers={"content-range": "0-4/5"},
        )
        if "/rest/v1/" in request.url.path
        else None
    )
    with pytest.raises(DataValidationError) as caught:
        market.load_electricity_prices(connection=cloud, cache_dir=tmp_path)
    assert "PRIVATE_INVALID_TIMESTAMP" not in str(caught.value)
    assert not list(tmp_path.glob("*.parquet"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_rejected(value):
    frame = pl.DataFrame(
        {
            "timestamp": [datetime(2023, 1, 1, tzinfo=UTC)],
            "price_eur_kwh": [value],
        }
    )
    with pytest.raises(DataValidationError, match="non-finite"):
        market._validate(frame, "electricity_prices", None, None)


def test_duplicate_timestamps_and_unordered_pages_rejected(cloud, fake_cloud, tmp_path):
    fake_cloud.rows["electricity_prices"][1]["timestamp"] = fake_cloud.rows[
        "electricity_prices"
    ][0]["timestamp"]
    with pytest.raises(DataValidationError, match="duplicate"):
        market.load_electricity_prices(connection=cloud, cache_dir=tmp_path)


def test_server_row_cap_does_not_truncate_pagination(cloud, fake_cloud, tmp_path):
    original = fake_cloud.handler

    def capped(request):
        if "/rest/v1/" in request.url.path and request.url.params.get("limit") != "0":
            fake_cloud.fault = None
            try:
                response = original(request)
            finally:
                fake_cloud.fault = capped
            return httpx.Response(
                200, json=response.json()[:1], headers=response.headers
            )

    fake_cloud.fault = capped
    frame = market.load_electricity_prices(
        connection=cloud, cache_dir=tmp_path, page_size=1000
    )
    assert frame.height == 5


@pytest.mark.parametrize("mode", ["empty_page", "repeat", "changed_count", "no_count"])
def test_incomplete_pagination_rejected(mode, cloud, fake_cloud, tmp_path):
    def fault(request):
        if "/rest/v1/" not in request.url.path:
            return None
        if mode == "empty_page":
            return httpx.Response(200, json=[], headers={"content-range": "*/5"})
        if mode == "no_count":
            return httpx.Response(200, json=[])
        if request.url.params.get("timestamp", "").startswith("gt."):
            if mode == "repeat":
                return httpx.Response(
                    200,
                    json=fake_cloud.rows["electricity_prices"][:2],
                    headers={"content-range": "0-1/3"},
                )
            return httpx.Response(200, json=[], headers={"content-range": "*/4"})

    fake_cloud.fault = fault
    with pytest.raises((DataValidationError, MissingDataError)):
        market.load_electricity_prices(
            connection=cloud, cache_dir=tmp_path, page_size=2
        )
    assert not list(tmp_path.glob("*.parquet"))


def test_invalid_refresh_preserves_previous_cache(cloud, fake_cloud, tmp_path):
    expected = market.load_electricity_prices(connection=cloud, cache_dir=tmp_path)
    fake_cloud.rows["electricity_prices"] = []
    with pytest.raises(MissingDataError):
        market.load_electricity_prices(
            connection=cloud, cache_dir=tmp_path, refresh=True
        )
    assert pl.read_parquet(next(tmp_path.glob("*.parquet"))).equals(expected)
    assert not list(tmp_path.glob("*.part"))


def test_empty_filtered_range_is_valid(cloud, tmp_path):
    frame = market.load_carbon_intensity(
        connection=cloud, cache_dir=tmp_path, start="2024-01-01T00:00:00Z"
    )
    assert frame.is_empty() and frame.schema["timestamp"] == pl.Datetime("us", "UTC")


@pytest.mark.parametrize(
    "options",
    [
        {"start": "2023-01-01"},
        {"start": "bad"},
        {"start": "2024-01-01T00:00:00Z", "end": "2023-01-01T00:00:00Z"},
        {"page_size": 0},
        {"max_age": -1},
    ],
)
def test_invalid_arguments(options, cloud, fake_cloud, tmp_path):
    with pytest.raises((ValueError, DataValidationError)):
        market.load_electricity_prices(connection=cloud, cache_dir=tmp_path, **options)
    assert not fake_cloud.calls
