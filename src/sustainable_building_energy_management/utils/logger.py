"""One rotating log per application run and process."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import traceback
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil

CHANNELS = {"etl", "training", "application"}
LOG = logging.getLogger("sustainable_building_energy_management.etl")
_SETUP_LOCK = threading.RLock()
_RUN_ID = None
_RUN_PID = None


def setup_logging(
    directory: Path | None = None,
    *,
    level=logging.INFO,
    max_bytes=10 * 1024 * 1024,
    backup_count=5,
    new_run=False,
):
    """Configure shared logging; call before starting worker threads.

    Each process gets timestamped files; repeated setup reuses its run ID.
    Pass new_run=True for another run in a notebook or long-lived process.
    The file is opened only when the first message is emitted.
    Rotation limits each run; earlier runs are retained.
    """
    global _RUN_ID, _RUN_PID
    directory = (
        Path(directory)
        if directory is not None
        else Path(__file__).resolve().parents[3] / "logs"
    )
    if max_bytes <= 0 or backup_count < 1:
        raise ValueError("Log rotation requires positive max_bytes and backup_count")
    directory.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)sZ | %(levelname)s | pid=%(process)d | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    with _SETUP_LOCK:
        if new_run or _RUN_ID is None or _RUN_PID != os.getpid():
            _RUN_PID = os.getpid()
            _RUN_ID = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%fZ") + f"_{_RUN_PID}"
        filename = directory.absolute() / f"{_RUN_ID}.log"
        LOG.setLevel(level)
        LOG.propagate = False
        if any(isinstance(handler, RotatingFileHandler)
               and handler.baseFilename == str(filename)
               and (handler.maxBytes, handler.backupCount) == (max_bytes, backup_count)
               for handler in LOG.handlers):
            return
        file_handler = RotatingFileHandler(
            filename,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            errors="backslashreplace",
            delay=True,
        )
        for handler in LOG.handlers[:]:
            LOG.removeHandler(handler)
            handler.close()
        for handler in (file_handler, logging.StreamHandler()):
            handler.setFormatter(formatter)
            LOG.addHandler(handler)


def get_logger(name: str, channel: str | None = None) -> logging.Logger:
    """Return a module logger under the shared logger, accepting legacy channels."""
    if channel is not None and channel not in CHANNELS:
        raise ValueError(f"Unknown logging channel: {channel!r}")
    return LOG.getChild(name)


def rss_mib():
    try:
        return psutil.Process().memory_info().rss / 2**20
    except (psutil.Error, OSError):
        return float("nan")


@contextlib.contextmanager
def stage(name, logger: logging.Logger | None = None):
    logger = logger if logger is not None else LOG
    start = time.monotonic()
    logger.info("START %s | RSS=%.1f MiB", name, rss_mib())
    try:
        yield
    except Exception as exc:
        # Preserve source locations without formatting arbitrary library error
        # messages, request URLs, response bodies, or source lines with secrets.
        locations = " -> ".join(
            f"{frame.filename}:{frame.lineno} ({frame.name})"
            for frame in traceback.extract_tb(exc.__traceback__)
        )
        logger.error(
            "FAILED %s | error=%s | seconds=%.2f | RSS=%.1f MiB | traceback=%s",
            name,
            type(exc).__name__,
            time.monotonic() - start,
            rss_mib(),
            locations,
        )
        raise
    else:
        logger.info(
            "DONE %s | seconds=%.2f | RSS=%.1f MiB",
            name,
            time.monotonic() - start,
            rss_mib(),
        )
