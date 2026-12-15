"""Prepare notebook-compatible data for the computational pipeline."""

from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
import platform
import subprocess

from .data_preprocessing import cache_files, load_panels, align_external_factors, sha256
from .data_validation import (verify_cache, read_issue_annotations, build_quality,
                              validate_processed_data, validate_external_cache)
from .feature_engineering import prepare_features


def _reproducibility_metadata():
    """Fingerprint the package that is executing, not the artifact destination."""
    package = Path(__file__).resolve().parents[1]
    metadata = {
        "python_version": platform.python_version(),
        "library_versions": {},
        "package_source_sha256": {
            path.relative_to(package).as_posix(): sha256(path)
            for path in sorted(package.rglob("*.py"))
        },
        "git_commit": None,
        "git_dirty": None,
    }
    for library in ("numpy", "pandas", "polars", "pyarrow", "scikit-learn",
                    "catboost", "joblib", "scipy", "threadpoolctl", "python-dateutil", "PyYAML"):
        try:
            metadata["library_versions"][library] = version(library)
        except PackageNotFoundError:
            continue
    checkout = package.parent.parent
    if (checkout / ".git").exists():
        for key, args in (
            ("git_commit", ["rev-parse", "HEAD"]),
            ("git_dirty", ["status", "--porcelain", "--untracked-files=normal"]),
        ):
            try:
                output = subprocess.run(
                    ["git", "--no-optional-locks", "-C", str(checkout), *args],
                    capture_output=True, check=True, timeout=5,
                ).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                continue
            metadata[key] = output.decode("ascii") if key == "git_commit" else bool(output)
    return metadata


def prepare_data(cache_dir, *, require_external=False):
    """Prepare data after ingestion. The future pipeline calls this function.

    Parameters
    ----------
    cache_dir : str or Path
        Shared cache directory, normally project_root / "data" / "cache".
        Contains the honda/ and external/ folders created by ingestion.
    require_external : bool
        Set True when running the full pipeline including impact analysis.

    Returns
    -------
    dict
        Four notebook-compatible data tables, raw sampling counts, feature
        inputs, source fingerprints and verified external factors.

    This function does not download data, write files, fit models or generate
    EDA charts. It never modifies the ingestion cache or notebook artifacts.
    """
    cache_dir = Path(cache_dir)
    data_dir = cache_dir / "honda"
    source_hashes = verify_cache(data_dir)
    raw, corrected, counts, sampling_gaps = load_panels(data_dir)
    annotations = read_issue_annotations(cache_files(data_dir)["issues"])
    quality = build_quality(raw, corrected, counts, sampling_gaps, annotations)
    validate_processed_data(raw, corrected, quality)
    external, hashes, external_coverage = validate_external_cache(
        cache_dir / "external", required=require_external)
    source_hashes.update(hashes)
    model_inputs = prepare_features(raw, quality)
    return {
        "raw_panel": raw,
        "corrected_panel": corrected,
        "raw_counts": counts,
        "quality": quality,
        "issue_annotations": annotations,
        "sampling_gaps": sampling_gaps,
        "source_hashes": source_hashes,
        "external_tables": external,
        "external_coverage": external_coverage,
        **model_inputs,
    }




def run_processing(project_root, *, require_external=True):
    """Pipeline entry: prepare local cached data and publish application artifacts.

    Call after ingestion. The project root is explicit so execution works
    regardless of the current working directory. Return the prepared tables
    for the next stage; the manifest is written last and records the sources.
    """
    import json
    import os
    import tempfile

    import pandas as pd

    from .data_preprocessing import (TZ, FREQ, GRID, EVALUATION, TARGETS,
                                     METERS, PV_WEATHER_SCREEN)
    from .feature_engineering import weekly_lags

    root = Path(project_root).resolve()
    stage = root / "artifacts" / "application_runs" / "processing"
    stage.mkdir(parents=True, exist_ok=True)
    # Never leave a failed rerun marked complete.
    (stage / "manifest.json").unlink(missing_ok=True)
    result = prepare_data(root / "data" / "cache", require_external=require_external)

    # Retain full tree feature frames, including statistical fallback inputs.
    # The model code selects the ordered columns from feature_columns.json.
    tables = {
        "raw_panel.parquet": result["raw_panel"],
        "corrected_panel.parquet": result["corrected_panel"],
        "raw_counts.parquet": result["raw_counts"],
        "quality.parquet": result["quality"],
        "issue_annotations.parquet": result["issue_annotations"],
        "signals.parquet": result["signals"],
        "actual.parquet": result["actual"],
        "weather.parquet": result["weather"],
        "office_features.parquet": result["feature_data"]["office_kw"][0],
        "lobby_features.parquet": result["feature_data"]["lobby_kw"][0],
        "ventilation_features.parquet": weekly_lags(
            result["signals"].ventilation_kw.clip(lower=0), GRID),
        "pv_features.parquet": result["weather"][["irradiance_wm2"]],
    }
    if len(result["external_tables"]) == 2:
        tables["external_factors.parquet"] = align_external_factors(
            EVALUATION.rename("timestamp"), result["external_tables"])
    files = [*tables, "feature_columns.json", "external_coverage.csv"]
    with tempfile.TemporaryDirectory(dir=stage) as directory:
        temporary = Path(directory)
        for name, table in tables.items():
            # Keep timestamp indices for panels; long tables have explicit columns.
            table.to_parquet(temporary / name, index=name not in {
                "quality.parquet", "issue_annotations.parquet"})
        feature_columns = {
            "features": result["features"],
            "groups": {target: item[1] for target, item in result["feature_data"].items()},
        }
        (temporary / "feature_columns.json").write_text(
            json.dumps(feature_columns, indent=2), encoding="utf-8")
        result["external_coverage"].to_csv(temporary / "external_coverage.csv", index=False)
        manifest = {
            "stage": "processing", "status": "complete",
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "calendar_start": "2018-01-01", "calendar_end_exclusive": "2024-01-01",
            "design_year": 2022, "evaluation_year": 2023,
            "rows_per_panel": len(GRID), "timezone": "UTC", "local_timezone": TZ,
            "frequency": FREQ, "targets": TARGETS,
            "meters": {t: METERS[t][0] for t in TARGETS},
            "pv_weather_screen": PV_WEATHER_SCREEN,
            "external_coverage_checked": bool(result["external_coverage"].Status.eq(
                "Calendar coverage checked").all()),
            "source_sha256": {p.relative_to(root).as_posix(): digest
                              for p, digest in result["source_hashes"].items()},
            "artifacts": {name: sha256(temporary / name) for name in files},
            "reproducibility": _reproducibility_metadata(),
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for name in files:
            os.replace(temporary / name, stage / name)
        # Avoid leaving an old aligned factor table when external data is absent.
        if "external_factors.parquet" not in tables:
            (stage / "external_factors.parquet").unlink(missing_ok=True)
        os.replace(temporary / "manifest.json", stage / "manifest.json")
    result["artifact_dir"] = stage
    result["manifest"] = manifest
    return result


__all__ = ["prepare_data", "run_processing", "align_external_factors"]
