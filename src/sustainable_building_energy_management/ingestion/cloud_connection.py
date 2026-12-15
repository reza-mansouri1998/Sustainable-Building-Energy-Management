"""Lazy, read-only Supabase reader connection and shared cache primitives."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from ..utils.exceptions import DataIngestionError, DataValidationError, MissingDataError
from ..utils.logger import get_logger

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = ROOT / "data" / "cache"
DEFAULT_MAX_AGE = 24 * 60 * 60
DEFAULT_URL = "https://rmmntsyhjamammzzpsek.supabase.co"
DEFAULT_PUBLISHABLE_KEY = "sb_publishable_yONKfw6TqVzJ0MD007zkAg_RpLsoPS5"
LOG = get_logger(__name__, channel="etl")
_TRANSIENT = {408, 429, 500, 502, 503, 504}
_RETRYABLE_TRANSPORT = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


class _StreamInterrupted(DataIngestionError):
    """Safe retry signal for a partially consumed transient response."""


@dataclass
class IngestionMetrics:
    """Counters shared by ingestion stages; byte counts include retry traffic."""

    files_retrieved: int = 0
    records_retrieved: int = 0
    cache_hits: int = 0
    downloaded_bytes: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **counts: int) -> None:
        with self._lock:
            for name, count in counts.items():
                setattr(self, name, getattr(self, name) + count)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                name: getattr(self, name)
                for name in (
                    "files_retrieved",
                    "records_retrieved",
                    "cache_hits",
                    "downloaded_bytes",
                )
            }


def _environment() -> dict[str, str]:
    # Read .env without mutating process state or overriding the environment.
    values = dotenv_values(ROOT / ".env")
    return {**{k: v for k, v in values.items() if v is not None}, **os.environ}


class CloudConnection:
    """One lazy, pooled HTTP client for anonymous, read-only dataset access."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        metrics: IngestionMetrics | None = None,
    ):
        if not 0 <= max_retries <= 8:
            raise ValueError("max_retries must be between 0 and 8")
        self.metrics = metrics if metrics is not None else IngestionMetrics()
        self._transport = transport
        self._max_retries = max_retries
        self._lock = threading.RLock()
        self._client: httpx.Client | None = None
        self._settings: dict[str, str] | None = None
        self._closed = False

    def _configuration(self) -> dict[str, str]:
        with self._lock:
            if self._settings is None:
                values = _environment()
                self._settings = {
                    name: values[name]
                    for name in (
                        "SUPABASE_URL",
                        "SUPABASE_PUBLISHABLE_KEY",
                    )
                    if name in values
                }
            return self._settings

    @property
    def source(self) -> str:
        """Cache identity, available without making a network request."""
        return (
            self._configuration()
            .get("SUPABASE_URL", DEFAULT_URL)
            .strip()
            .rstrip("/")
        )

    def _configure(self) -> httpx.Client:
        if self._closed:
            raise DataIngestionError("Reader connection is closed")
        if self._client is not None:
            return self._client
        values = self._configuration()
        url = self.source
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise DataValidationError("SUPABASE_URL must be an HTTPS project origin")
        key = values.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
        if not key:
            if url != DEFAULT_URL:
                raise MissingDataError("A custom Supabase URL requires SUPABASE_PUBLISHABLE_KEY")
            key = DEFAULT_PUBLISHABLE_KEY
        if not key.startswith("sb_publishable_"):
            raise DataValidationError(
                "Reader configuration requires a publishable key; administrative keys are forbidden"
            )
        self._client = httpx.Client(
            base_url=url,
            headers={
                "apikey": key,
                "Accept-Encoding": "identity",
            },
            timeout=httpx.Timeout(connect=15, read=120, write=30, pool=30),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
            follow_redirects=False,
            transport=self._transport,
        )
        return self._client

    @staticmethod
    def _backoff(attempt: int) -> None:
        time.sleep(min(8.0, 0.5 * 2**attempt) + random.uniform(0, 0.25))

    def _open(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        # POST is permitted only for Storage's read-only listing endpoint.
        allowed = (
            method == "GET"
            and (
                path.startswith("/storage/v1/object/authenticated/honda-data/")
                or path in {"/rest/v1/electricity_prices", "/rest/v1/carbon_intensity"}
            )
        ) or (method == "POST" and path == "/storage/v1/object/list/honda-data")
        if not allowed or ".." in path or "?" in path or "#" in path:
            raise DataValidationError(
                "Only supported read-only reader operations are allowed"
            )
        headers = httpx.Headers(kwargs.pop("headers", {}))
        if "authorization" in headers or "apikey" in headers:
            raise DataValidationError("Reader headers cannot override the publishable key")
        with self._lock:
            client = self._configure()
        request = client.build_request(method, path, headers=headers, **kwargs)
        return client.send(request, stream=True)

    @contextmanager
    def stream(self, method: str, path: str, **kwargs: Any) -> Iterator[httpx.Response]:
        """Open a validated response; callers consume it inside this context."""
        response = None
        try:
            for attempt in range(self._max_retries + 1):
                try:
                    response = self._open(method, path, **kwargs)
                except _RETRYABLE_TRANSPORT:
                    if attempt == self._max_retries:
                        raise DataIngestionError(
                            "Cloud request transport failed"
                        ) from None
                    self._backoff(attempt)
                    continue
                except httpx.TransportError:
                    raise DataIngestionError(
                        "Cloud transport configuration failed"
                    ) from None
                if response.status_code in _TRANSIENT and attempt < self._max_retries:
                    response.close()
                    self._backoff(attempt)
                    continue
                if response.status_code == 404:
                    raise MissingDataError(
                        "Requested cloud resource was not found (HTTP 404)"
                    )
                if not response.is_success:
                    raise DataIngestionError(
                        f"Cloud read failed (HTTP {response.status_code})"
                    )
                break
            yield response
        except _RETRYABLE_TRANSPORT:
            raise _StreamInterrupted("Cloud response stream was interrupted") from None
        except httpx.TransportError:
            raise DataIngestionError("Cloud transport configuration failed") from None
        finally:
            if response is not None:
                response.close()

    def read_json(
        self, method: str, path: str, **kwargs: Any
    ) -> tuple[Any, httpx.Headers]:
        """Read bounded API pages, retrying interrupted response bodies."""
        for attempt in range(self._max_retries + 1):
            try:
                with self.stream(method, path, **kwargs) as response:
                    body = b"".join(self.iter_bytes(response))
                    try:
                        return json.loads(body), response.headers
                    except (ValueError, UnicodeError):
                        raise DataValidationError(
                            "Cloud API returned invalid JSON"
                        ) from None
            except _StreamInterrupted:
                if attempt == self._max_retries:
                    raise
                self._backoff(attempt)

    def iter_bytes(self, response: httpx.Response) -> Iterator[bytes]:
        """Count transferred bytes while keeping file memory bounded."""
        for chunk in response.iter_bytes():
            self.metrics.add(downloaded_bytes=len(chunk))
            yield chunk

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
        if self._settings is not None:
            self._settings.clear()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@contextmanager
def connection_scope(connection: CloudConnection | None) -> Iterator[CloudConnection]:
    """Close internally owned connections and preserve caller-owned connections."""
    if connection is not None:
        yield connection
    else:
        with CloudConnection() as owned:
            yield owned


def safe_path(root: Path, key: str) -> Path:
    """Reject traversal, symlink escapes and Windows aliases on every platform."""
    parts = PurePosixPath(key).parts
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)
    }
    if (
        not key
        or not parts
        or key != "/".join(parts)
        or key.startswith("/")
        or any(
            part in {".", ".."}
            or part.endswith((".", " "))
            or any(c in part for c in '\\:<>"|?*')
            or any(ord(c) < 32 for c in part)
            or part.split(".")[0].upper() in reserved
            for part in parts
        )
    ):
        raise DataValidationError("Unsafe dataset path")
    result = root.joinpath(*parts)

    def canonical(path: Path) -> Path:
        # Windows may return an extended prefix for a long, partially existing
        # path. Normalize drive and UNC prefixes before comparing ancestry.
        value = str(path.resolve())
        if os.name == "nt":
            if value.startswith("\\\\?\\UNC\\"):
                value = "\\\\" + value[8:]
            elif value.startswith("\\\\?\\"):
                value = value[4:]
        return Path(value)

    resolved_root, resolved_result = canonical(root), canonical(result)
    if not resolved_result.is_relative_to(resolved_root):
        raise DataValidationError("Dataset path escapes the cache directory")
    return result


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("version") == 1 else {}
    except (OSError, ValueError, UnicodeError):
        return {}


def fresh(checked_at: Any, max_age: float) -> bool:
    return (
        isinstance(checked_at, (int, float)) and 0 <= time.time() - checked_at < max_age
    )


@contextmanager
def atomic_target(path: Path) -> Iterator[Path]:
    """Publish in the same directory only after the caller validates the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_manifest(path: Path, data: dict[str, Any]) -> None:
    with atomic_target(path) as temporary:
        temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
