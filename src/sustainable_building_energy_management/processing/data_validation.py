"""Cache integrity and interval quality flags from Notebook 01.

Quality flags describe the input readings, not whether an anomaly is real.
The operational, development and accounting masks have different purposes.
"""

import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import yaml

from .data_preprocessing import (
    FREQ, STEP, GRID, HISTORY, EVALUATION, PV_START, METERS, TARGETS,
    cache_files, required_files, sha256,
)


def verify_cache(data_dir):
    """Check the exact required Honda file inventory against its manifest."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run ingestion first.")
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    hashes = {}
    for path in required_files(cache_files(data_dir)):
        key = path.relative_to(data_dir).as_posix()
        entry = entries.get(key)
        if (entry is None or not path.is_file() or path.stat().st_size != entry["size"]
                or sha256(path) != entry["sha256"]):
            raise ValueError(f"Missing or changed cache file: {key}. Run ingestion again.")
        hashes[path] = entry["sha256"]
    return hashes


def issue_timestamp(value):
    try:
        return pd.to_datetime(float(value), unit="s", utc=True)
    except (TypeError, ValueError):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            raise ValueError("Issue timestamp has no timezone.")
        return stamp.tz_convert("UTC")


def read_issue_annotations(issues_file):
    """Read publisher annotations, using the subject in the YAML filename."""
    subjects = {info[0]: target for target, info in METERS.items()}
    records = []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with zipfile.ZipFile(issues_file) as archive:
        for member in sorted(archive.namelist()):
            filename = Path(member).name
            subject = next((meter for meter in subjects if filename.startswith(meter + "_issues_")), None)
            if subject is None or not filename.endswith((".yaml", ".yml")):
                continue
            for issue in (yaml.load(archive.read(member), Loader=loader) or {}).values():
                if not isinstance(issue, dict) or not {"time_start", "time_end"} <= issue.keys():
                    continue
                start = issue_timestamp(issue["time_start"])
                end = issue_timestamp(issue["time_end"])
                reference = str(issue.get("reference", ""))
                records.append({
                    "target": subjects[subject], "subject_meter": subject,
                    "reference": reference, "start": start, "end": end,
                    "reason": str(issue.get("reason", "")),
                    "comment": str(issue.get("comment", "")),
                    "correction": str(issue.get("correction", "")), "source": member,
                    "exact_power_channel": reference == subject + ".P",
                    "device_wide": reference == subject,
                    "applies_to_power": reference in (subject, subject + ".P"),
                    "timing_valid": False, "independently_confirmed_fault": False,
                })

    annotations = pd.DataFrame(records).drop_duplicates(
        subset=["target", "reference", "start", "end", "reason", "correction"]
    ).reset_index(drop=True)
    if annotations[["start", "end"]].isna().any().any() or (annotations.end < annotations.start).any():
        raise ValueError("Invalid issue interval. Inspect the publisher annotations.")

    return annotations


def issue_mask(target, annotations):
    mask = np.zeros(len(GRID), dtype=bool)
    issues = annotations.loc[(annotations.target == target) & annotations.applies_to_power]
    for start, end in issues[["start", "end"]].itertuples(index=False, name=None):
        # Half-open intervals; point issues cover their containing quarter.
        left = GRID.searchsorted(start.floor(FREQ), side="left")
        right = GRID.searchsorted(end, side="left")
        if start == end and GRID[0] <= start < GRID[-1] + STEP:
            right = left + 1
        mask[left:right] = True
    return mask


def build_quality(raw_panel, corrected_panel, raw_counts, sampling_gaps, annotations):
    """Build the exact long-format Notebook 01 quality table."""
    quality_frames = []
    for target in TARGETS:
        raw = raw_panel[target]
        corrected = corrected_panel[target]
        flags = pd.DataFrame(index=GRID)
        flags["target"] = target
        flags["raw_count"] = raw_counts[target]
        flags["raw_missing"] = raw.isna()
        flags["material_negative"] = raw < -0.1
        flags["corrected_missing"] = corrected.isna()
        tolerance = np.maximum(0.5, 0.05 * corrected.abs())
        flags["raw_corrected_disagreement"] = (raw - corrected).abs() > tolerance
        flags["publisher_issue"] = issue_mask(target, annotations)
        flags["operational_ok"] = ~(flags.raw_missing | flags.material_negative)
        flags["accounting_ok"] = (flags.operational_ok & ~flags.corrected_missing
                                  & ~flags.raw_corrected_disagreement & ~flags.publisher_issue)
        quality_frames.append(flags.reset_index())

    quality = pd.concat(quality_frames, ignore_index=True)
    quality["target"] = pd.Categorical(quality.target, categories=TARGETS, ordered=True)

    # Sparse readings are a diagnostic only; do not modify eligibility masks.
    nominal_counts = {t: max(1, int(900 / sampling_gaps[t])) for t in TARGETS}
    minimum_counts = {t: max(1, int(np.ceil(v / 2))) for t, v in nominal_counts.items()}
    quality["sparse_raw"] = (quality.raw_count > 0) & (
        quality.raw_count < quality.target.map(minimum_counts).astype(int))
    quality["development_ok"] = (quality.operational_ok & quality.timestamp.isin(HISTORY)
        & ((quality.target != "pv_kw") | (quality.timestamp >= PV_START)))
    return quality


def validate_processed_data(raw_panel, corrected_panel, quality):
    """Fail early if the processing handoff violates the notebook contract."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(raw_panel.index.equals(GRID) and corrected_panel.index.equals(GRID),
            "Panels must cover the complete UTC quarter-hour grid.")
    require(raw_panel.columns.equals(corrected_panel.columns), "Panel columns differ.")
    require(len(quality) == len(GRID) * len(TARGETS), "Incomplete quality grid.")
    require(not quality.duplicated(["timestamp", "target"]).any(), "Duplicate quality rows.")
    require(set(quality.target) == set(TARGETS), "Unexpected quality targets.")
    for target in TARGETS:
        flags = quality.loc[quality.target.eq(target)].set_index("timestamp")
        require(flags.index.equals(GRID), f"Quality timestamps differ: {target}")
        require(not (flags.accounting_ok & ~flags.operational_ok).any(), "Invalid accounting mask.")
        expected = flags.operational_ok & flags.index.isin(HISTORY)
        if target == "pv_kw":
            expected &= flags.index >= PV_START
        require(expected.equals(flags.development_ok), f"Invalid development mask: {target}")
    require(not (raw_panel.pv_weather_ok & raw_panel.irradiance_night_conflict).any(),
            "Night conflict accepted as valid weather.")
    require(not (raw_panel.pv_weather_ok & raw_panel.irradiance_flatline).any(),
            "Flatline accepted as valid weather.")
    require(raw_panel.loc[~raw_panel.pv_weather_ok, "pv_irradiance_wm2"].isna().all(),
            "Invalid irradiance should remain missing.")
    require(raw_panel.loc[raw_panel.pv_weather_ok & ~raw_panel.solar_daylight,
                          "pv_irradiance_wm2"].eq(0).all(), "Valid nighttime irradiance must be zero.")


def validate_external_cache(external_dir, *, required=False):
    """Verify external data as in Notebook 01, without filling missing values.

    Missing files may be allowed for measurement processing; impact analysis
    requires both tables. Corrupted files always raise an error.
    Returns tables, source hashes and a compact coverage table.
    """
    external_dir = Path(external_dir)
    tables, hashes, rows = {}, {}, []
    for name in ("electricity_prices", "carbon_intensity"):
        path = external_dir / f"{name}_full.parquet"
        meta_path = path.with_suffix(".json")
        if not path.is_file() or not meta_path.is_file():
            if required:
                raise FileNotFoundError(f"Missing external cache or metadata: {name}")
            rows.append({"Dataset": name, "Status": "Missing cache or metadata"})
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if path.stat().st_size != meta["size"] or sha256(path) != meta["sha256"]:
            raise ValueError(f"External cache fingerprint mismatch: {name}")
        frame = pd.read_parquet(path)
        col = "price_eur_kwh" if name == "electricity_prices" else "carbon_kg_kwh"
        if list(frame.columns) != ["timestamp", col] or len(frame) != meta["rows"]:
            raise ValueError(f"Unexpected external schema or row count: {name}")
        if not isinstance(frame.timestamp.dtype, pd.DatetimeTZDtype):
            raise ValueError(f"Timezone-aware timestamps required: {name}")
        times = pd.DatetimeIndex(frame.timestamp.dt.tz_convert("UTC"))
        if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
            raise ValueError(f"Invalid external timestamps: {name}")
        frequency = "15min" if name == "carbon_intensity" else "h"
        if not times.equals(times.floor(frequency)) or not np.isfinite(frame[col]).all():
            raise ValueError(f"Off-grid or invalid external values: {name}")
        if name == "carbon_intensity" and (frame[col] < 0).any():
            raise ValueError("Negative carbon intensity")
        expected = EVALUATION if name == "carbon_intensity" else EVALUATION[::4]
        matched = len(expected.intersection(times))
        rows.append({"Dataset": name, "Manifest rows": meta["rows"],
                     "Status": "Calendar coverage checked", "2023 matched timestamps": matched,
                     "Expected": len(expected), "Coverage (%)": 100 * matched / len(expected)})
        tables[name] = frame.assign(timestamp=times)
        hashes[path] = meta["sha256"]
    return tables, hashes, pd.DataFrame(rows)
