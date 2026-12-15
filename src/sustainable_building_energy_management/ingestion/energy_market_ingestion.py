"""Raw electricity-price and carbon observations from the public Data API."""

from __future__ import annotations

import hashlib
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ..utils.exceptions import DataValidationError, MissingDataError
from ..utils.logger import get_logger
from .cloud_connection import (
    DEFAULT_CACHE,
    DEFAULT_MAX_AGE,
    CloudConnection,
    atomic_target,
    connection_scope,
    file_sha256,
    fresh,
    read_manifest,
    safe_path,
    write_manifest,
)

LOG = get_logger(__name__, channel="etl")
# Verified in scripts/upload_external_datasets.py: timestamptz PRIMARY KEY,
# double precision NOT NULL; units are EUR/kWh and kg direct CO2/kWh respectively.
TABLE_COLUMNS = {
    "electricity_prices": "price_eur_kwh",
    "carbon_intensity": "carbon_kg_kwh",
}
REFERENCE_COUNTS = {"electricity_prices": 3193}


def _utc(value: str | datetime | None) -> str | None:
    if value is None:
        return None
    try:
        instant = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(instant, datetime) or instant.utcoffset() is None:
            raise ValueError
        return instant.astimezone(UTC).isoformat()
    except (ValueError, TypeError, OverflowError):
        raise DataValidationError(
            "Time filters require timezone-aware ISO timestamps"
        ) from None


def _validate(
    frame: pl.DataFrame, table: str, start: str | None, end: str | None
) -> pl.DataFrame:
    column = TABLE_COLUMNS[table]
    if frame.columns != ["timestamp", column]:
        raise DataValidationError(f"{table}: expected timestamp and {column} columns")
    if frame.schema != pl.Schema(
        {"timestamp": pl.Datetime("us", "UTC"), column: pl.Float64}
    ):
        raise DataValidationError(
            f"{table}: expected UTC timestamps and float64 values"
        )
    timestamps = frame["timestamp"]
    values = frame[column]
    if (
        timestamps.null_count()
        or values.null_count()
        or not values.is_finite().all()
        or timestamps.n_unique() != frame.height
        or not timestamps.is_sorted()
    ):
        raise DataValidationError(
            f"{table}: missing, unordered, duplicate or non-finite observations"
        )
    if (
        table == "electricity_prices"
        and frame.height
        and (
            timestamps.dt.minute().ne(0)
            | timestamps.dt.second().ne(0)
            | timestamps.dt.microsecond().ne(0)
        ).any()
    ):
        raise DataValidationError("electricity_prices: expected hourly UTC timestamps")
    if table == "carbon_intensity" and (values < 0).any():
        raise DataValidationError(
            "carbon_intensity: negative carbon values violate source contract"
        )
    if frame.height and (
        (start and timestamps.min() < datetime.fromisoformat(start))
        or (end and timestamps.max() >= datetime.fromisoformat(end))
    ):
        raise DataValidationError(f"{table}: observations outside requested time range")
    # Coverage is deliberately not required to be contiguous: source gaps are legitimate.
    return frame


def _page_frame(rows: list[dict[str, Any]], table: str) -> pl.DataFrame:
    column = TABLE_COLUMNS[table]
    try:
        frame = pl.from_dicts(rows, infer_schema_length=None)
        if set(frame.columns) != {"timestamp", column}:
            raise ValueError
        frame = frame.select("timestamp", column)
        if (
            frame.schema["timestamp"] != pl.String
            or not frame.schema[column].is_numeric()
        ):
            raise ValueError
        if not frame["timestamp"].str.contains(r"(Z|[+-]\d{2}:\d{2})$").all():
            raise ValueError
        return frame.with_columns(
            pl.col("timestamp").str.to_datetime(
                time_unit="us", time_zone="UTC", strict=True
            ),
            pl.col(column).cast(pl.Float64, strict=True),
        )
    except (ValueError, TypeError, pl.exceptions.PolarsError):
        raise DataValidationError(
            f"{table}: API rows violate the timestamp/float64 schema"
        ) from None


def _count(headers: Any) -> int:
    try:
        count = headers["content-range"].rsplit("/", 1)[1]
        result = int(count)
        if result < 0:
            raise ValueError
        return result
    except (KeyError, ValueError, IndexError, TypeError):
        raise DataValidationError(
            "Data API must provide an exact Content-Range count"
        ) from None


def _retrieve(
    cloud: CloudConnection,
    table: str,
    start: str | None,
    end: str | None,
    page_size: int,
) -> pl.DataFrame:
    column = TABLE_COLUMNS[table]
    filters = []
    if start:
        filters.append(("timestamp", f"gte.{start}"))
    if end:
        filters.append(("timestamp", f"lt.{end}"))
    base = [("select", f"timestamp,{column}"), ("order", "timestamp.asc"), *filters]
    pages = []
    cursor = None
    received = 0
    total = None
    while True:
        params = [*base, ("limit", str(page_size))]
        if cursor is not None:
            params.append(("timestamp", f"gt.{cursor}"))
        rows, headers = cloud.read_json(
            "GET",
            f"/rest/v1/{table}",
            params=params,
            headers={"Prefer": "count=exact", "Accept-Profile": "public"},
        )
        remaining = _count(headers)
        if total is None:
            total = remaining
        if received + remaining != total:
            raise DataValidationError(
                f"{table}: source row count changed during pagination; retry refresh"
            )
        # Validate JSON field types before DataFrame construction can coerce
        # booleans or numeric strings. Numeric and time-series checks below
        # remain vectorized; this is only structural validation at the API edge.
        if not isinstance(rows, list) or any(
            not isinstance(row, dict)
            or set(row) != {"timestamp", column}
            or not isinstance(row["timestamp"], str)
            or type(row[column]) not in {int, float}
            for row in rows
        ):
            raise DataValidationError(
                f"{table}: API rows violate the timestamp/float64 schema"
            )
        if not rows:
            if received != total:
                raise MissingDataError(
                    f"{table}: API pagination ended before all records arrived"
                )
            break
        frame = _validate(_page_frame(rows, table), table, start, end)
        first, last = frame["timestamp"].min(), frame["timestamp"].max()
        if cursor is not None and first <= datetime.fromisoformat(cursor):
            raise DataValidationError(
                f"{table}: pagination repeated or skipped its cursor contract"
            )
        received += frame.height
        if received > total:
            raise DataValidationError(
                f"{table}: API returned more rows than its exact count"
            )
        pages.append(frame)
        cursor = last.isoformat()
        if received == total:
            break
    # Check total once more without the cursor: inserts/deletes behind it cannot
    # otherwise be detected by keyset pagination. Data API cannot freeze a DB snapshot.
    _, headers = cloud.read_json(
        "GET",
        f"/rest/v1/{table}",
        params=[*base, ("limit", "0")],
        headers={"Prefer": "count=exact", "Accept-Profile": "public"},
    )
    if _count(headers) != total:
        raise DataValidationError(f"{table}: source row count changed during retrieval")
    if not total and start is None and end is None:
        raise MissingDataError(
            f"{table}: full source table is empty or inaccessible to reader"
        )
    frame = (
        pl.concat(pages, rechunk=False)
        if pages
        else pl.DataFrame(
            schema={"timestamp": pl.Datetime("us", "UTC"), column: pl.Float64}
        )
    )
    _validate(frame, table, start, end)
    if start is None and end is None and table in REFERENCE_COUNTS:
        LOG.info(
            "%s: retrieved=%d | historical reference=%d (informational)",
            table,
            frame.height,
            REFERENCE_COUNTS[table],
        )
    cloud.metrics.add(records_retrieved=frame.height)
    return frame


def load_energy_market_table(
    table: str,
    *,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    connection: CloudConnection | None = None,
    cache_dir: Path | str | None = None,
    refresh: bool = False,
    max_age: float = DEFAULT_MAX_AGE,
    page_size: int = 1000,
) -> pl.DataFrame:
    """Return raw UTC observations; start is inclusive and end exclusive.

    Unfiltered and filtered requests have distinct, validated Parquet caches.
    Fresh caches require no credentials. Negative prices and historical gaps
    are preserved. Set max_age=0 to re-query, or refresh=True to force retrieval.
    """
    if table not in TABLE_COLUMNS:
        raise ValueError("Unknown energy market table")
    if not 1 <= page_size <= 1000 or not math.isfinite(max_age) or max_age < 0:
        raise ValueError("page_size must be 1..1000 and max_age finite and nonnegative")
    start, end = _utc(start), _utc(end)
    if start and end and start >= end:
        raise DataValidationError("Time range start must precede end")
    query = {"table": table, "start": start, "end": end}
    suffix = (
        "full"
        if start is None and end is None
        else hashlib.sha256(repr(query).encode()).hexdigest()[:24]
    )
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE / "external"
    path = safe_path(cache, f"{table}_{suffix}.parquet")
    manifest_path = safe_path(cache, f"{table}_{suffix}.json")
    with connection_scope(connection) as cloud:
        manifest = read_manifest(manifest_path)
        if (
            not refresh
            and manifest.get("source") == cloud.source
            and manifest.get("query") == query
            and fresh(manifest.get("checked_at"), max_age)
        ):
            try:
                if path.stat().st_size == manifest.get("size") and file_sha256(
                    path
                ) == manifest.get("sha256"):
                    frame = _validate(pl.read_parquet(path), table, start, end)
                    if frame.height == manifest.get("rows") and (
                        frame.height or start is not None or end is not None
                    ):
                        cloud.metrics.add(cache_hits=1)
                        return frame
            except (OSError, DataValidationError, pl.exceptions.PolarsError):
                LOG.info("Rebuilding invalid %s cache", table)
        frame = _retrieve(cloud, table, start, end, page_size)
        with atomic_target(path) as temporary:
            frame.write_parquet(temporary, compression="zstd", statistics=True)
            manifest = {
                "version": 1,
                "source": cloud.source,
                "query": query,
                "checked_at": time.time(),
                "rows": frame.height,
                "size": temporary.stat().st_size,
                "sha256": file_sha256(temporary),
            }
        write_manifest(manifest_path, manifest)
        return frame


def load_electricity_prices(**kwargs: Any) -> pl.DataFrame:
    """Load timestamp and price_eur_kwh; see load_energy_market_table options."""
    return load_energy_market_table("electricity_prices", **kwargs)


def load_carbon_intensity(**kwargs: Any) -> pl.DataFrame:
    """Load Agora's direct fossil CO2 from German electricity production (kg/kWh).

    Hourly factors are repeated over four UTC quarters; source gaps are retained.
    The factors cover production, not consumption, lifecycle or marginal emissions.
    See load_energy_market_table for query and cache options.
    """
    return load_energy_market_table("carbon_intensity", **kwargs)


def load_energy_market_data(
    *, connection: CloudConnection | None = None, **kwargs: Any
) -> dict[str, pl.DataFrame]:
    """Load both independent raw tables with one shared reader session."""
    with connection_scope(connection) as cloud:
        return {
            table: load_energy_market_table(table, connection=cloud, **kwargs)
            for table in TABLE_COLUMNS
        }
