# TERMINAL COMMANDS (run from project root, after pip install -e .)
#
# Run the complete pipeline: ingestion -> processing -> training -> evaluation
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage all
#
# Run only ingestion (download or reuse local source cache)
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage ingestion
#
# Run only processing (requires the local ingestion cache)
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage processing
#
# Run only training (requires completed processing artifacts)
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage training
#
# Run only evaluations (requires completed processing and training artifacts)
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage evaluation
#
# Optional: retrieve only building data or only external market factors
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage building-energy
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage energy-market
#
# Optional: force a fresh cloud download
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage ingestion --refresh
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage all --refresh
#
# Optional: show available commands
# python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --help

"""Run the selected notebook methodology without executing any notebooks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..utils.logger import get_logger, rss_mib, setup_logging, stage

LOG = get_logger(__name__, channel="etl")
ROOT = Path(__file__).resolve().parents[3]
STAGES = ("building-energy", "energy-market", "ingestion", "processing", "training", "evaluation", "all")
INGESTION_STAGES = {"building-energy", "energy-market", "ingestion", "all"}
OUTPUT_STAGES = ("processing", "forecasting", "anomaly_detection", "financial_environmental", "evaluation")


class PipelineInputError(ValueError):
    """An actionable error about a missing or inconsistent local stage."""


def run_building_energy_ingestion(*, connection=None, refresh=False, **kwargs):
    """Download or reuse the original building files."""
    from ..ingestion.building_energy_ingestion import retrieve_building_energy_data

    with stage("building-energy", logger=LOG):
        return retrieve_building_energy_data(connection=connection, refresh=refresh, **kwargs)


def run_energy_market_ingestion(*, connection=None, refresh=False, **kwargs):
    """Download or reuse electricity prices and carbon intensity."""
    from ..ingestion.energy_market_ingestion import load_energy_market_data

    with stage("energy-market", logger=LOG):
        return load_energy_market_data(connection=connection, refresh=refresh, **kwargs)


def run_ingestion(*, connection=None, refresh=False):
    """Keep the existing public ingestion entry point for Notebook 01."""
    from ..ingestion.cloud_connection import connection_scope

    with connection_scope(connection) as cloud:
        return {
            "building-energy": run_building_energy_ingestion(connection=cloud, refresh=refresh),
            "energy-market": run_energy_market_ingestion(connection=cloud, refresh=refresh),
        }


def application_dir(root):
    return Path(root) / "artifacts" / "application_runs"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def invalidate(root, names):
    """Remove completion receipts, not data files, before replacing a stage."""
    for name in names:
        (application_dir(root) / name / "manifest.json").unlink(missing_ok=True)


def check_source_changes(root):
    """Invalidate old application receipts if ingestion changed a used source."""
    path = application_dir(root) / "processing" / "manifest.json"
    if not path.is_file():
        return
    try:
        sources = json.loads(path.read_text(encoding="utf-8"))["source_sha256"]
        unchanged = bool(sources) and all(
            (Path(root) / name).is_file() and file_hash(Path(root) / name) == digest
            for name, digest in sources.items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        unchanged = False
    if not unchanged:
        invalidate(root, OUTPUT_STAGES)
        LOG.info("Source cache changed; rerun processing, training and evaluation.")


def checked_manifest(root, name):
    """Require a completed stage and validate every recorded artifact hash."""
    from ..processing.data_preprocessing import TARGETS, TZ, FREQ

    folder = application_dir(root) / name
    path = folder / "manifest.json"
    command = "training" if name in {"forecasting", "anomaly_detection"} else name
    hint = f"Run --stage {command} first."
    if not path.is_file():
        raise PipelineInputError(f"Missing completed {name} artifacts. {hint}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "complete" or manifest.get("stage") != name
                or set(manifest.get("targets", [])) != set(TARGETS)
                or (manifest.get("timezone"), manifest.get("local_timezone"), manifest.get("frequency")) != ("UTC", TZ, FREQ)
                or not manifest.get("artifacts")):
            raise ValueError("Invalid manifest")
        for filename, digest in manifest["artifacts"].items():
            artifact = folder / filename
            if (Path(filename).name != filename or not artifact.is_file()
                    or file_hash(artifact) != digest):
                raise ValueError("Artifact does not match manifest")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise PipelineInputError(f"Incomplete or changed {name} artifacts. {hint}") from exc
    return folder, manifest, file_hash(path)


def read_artifact(folder, manifest, filename):
    """Read only files declared in the verified stage manifest."""
    if filename not in manifest["artifacts"]:
        raise PipelineInputError(f"Required {filename} is missing from {folder.name}. Rerun its stage.")
    return folder / filename


def load_processed(root):
    """Restore the processing result needed by training/evaluation, without reprocessing."""
    import pandas as pd
    from ..processing.data_preprocessing import TARGETS, GRID, EVALUATION, align_external_factors

    folder, manifest, _ = checked_manifest(root, "processing")

    def table(name):
        return pd.read_parquet(read_artifact(folder, manifest, name + ".parquet"))

    columns = json.loads(read_artifact(folder, manifest, "feature_columns.json").read_text(encoding="utf-8"))
    result = {name: table(name) for name in (
        "raw_panel", "corrected_panel", "quality", "signals", "actual", "weather")}
    quality = result["quality"]
    result["flags"] = {t: quality.loc[quality.target.eq(t)].set_index("timestamp").sort_index() for t in TARGETS}
    result["features"] = columns["features"]
    result["feature_data"] = {
        t: (table(t.removesuffix("_kw") + "_features"), columns["groups"][t])
        for t in ("office_kw", "lobby_kw")
    }
    # The processing stage saved already-aligned factors on the 2023 UTC grid.
    # Restore the hourly price and quarter-hour carbon inputs from that snapshot.
    # Missing factors remain missing; neither raw cache nor cloud is needed here.
    factors = table("external_factors")
    if not factors.index.equals(EVALUATION):
        raise PipelineInputError("External factors have an unexpected time grid. Run --stage processing.")
    prices = factors["price_eur_kwh"].groupby(factors.index.floor("h")).first()
    carbon = factors["carbon_kg_kwh"]
    result["external_tables"] = {
        "electricity_prices": prices.dropna().rename_axis("timestamp").reset_index(),
        "carbon_intensity": carbon.dropna().rename_axis("timestamp").reset_index(),
    }
    if not align_external_factors(factors.index, result["external_tables"]).equals(factors):
        raise PipelineInputError("Saved external factors cannot be restored exactly. Run --stage processing.")
    for name in ("raw_panel", "corrected_panel", "signals", "actual", "weather"):
        if not result[name].index.equals(GRID):
            raise PipelineInputError("Processed time grid is incomplete. Run --stage processing.")
    for t, flags in result["flags"].items():
        if not flags.index.equals(GRID):
            raise PipelineInputError(f"Quality flags for {t} are incomplete. Run --stage processing.")
    result.update(manifest=manifest, artifact_dir=folder)
    return result


def load_trained(root, prepared):
    """Restore fitted references, detectors and historical outputs; never refit."""
    import joblib
    import pandas as pd
    from ..training.anomaly_detection import prepare_detection_frames

    _, processing_manifest, processing_hash = checked_manifest(root, "processing")
    if prepared["manifest"] != processing_manifest:
        raise PipelineInputError("Processing changed during loading. Rerun the stage.")
    f_dir, f_manifest, f_hash = checked_manifest(root, "forecasting")
    a_dir, a_manifest, _ = checked_manifest(root, "anomaly_detection")
    if (f_manifest.get("processing_manifest_sha256") != processing_hash
            or a_manifest.get("processing_manifest_sha256") != processing_hash
            or a_manifest.get("forecast_manifest_sha256") != f_hash
            or a_manifest.get("forecast_selection_sha256") != f_manifest.get("selection_sha256")):
        raise PipelineInputError("Training artifacts belong to different runs. Run --stage training.")

    def load_table(folder, manifest, name):
        return pd.read_parquet(read_artifact(folder, manifest, name))

    def config(folder, manifest, name):
        return json.loads(read_artifact(folder, manifest, name).read_text(encoding="utf-8"))

    forecasts = {
        "selected": load_table(f_dir, f_manifest, "anomaly_input.parquet"),
        "comparison": load_table(f_dir, f_manifest, "comparison_forecasts.parquet"),
        "development": load_table(f_dir, f_manifest, "development_forecasts.parquet"),
        "configuration": config(f_dir, f_manifest, "forecast_configuration.json"),
        "manifest": f_manifest, "artifact_dir": f_dir,
    }
    # Joblib is only for locally generated, trusted application files.
    # Checksums detect corruption, not malicious model files from other people.
    forecasts["bundles"] = joblib.load(read_artifact(f_dir, f_manifest, "forecast_models.joblib"))
    frames, scales = prepare_detection_frames(prepared, forecasts["selected"])
    anomalies = {
        "alerts": load_table(a_dir, a_manifest, "anomaly_results.parquet"),
        "impact": load_table(a_dir, a_manifest, "impact_input.parquet"),
        "events": load_table(a_dir, a_manifest, "anomaly_events.parquet"),
        "configuration": config(a_dir, a_manifest, "anomaly_configuration.json"),
        "states": joblib.load(read_artifact(a_dir, a_manifest, "anomaly_models.joblib")),
        "frames": frames, "scales": scales, "manifest": a_manifest, "artifact_dir": a_dir,
    }
    return {"forecasting": forecasts, "anomaly_detection": anomalies}


def run_pipeline(*, selected_stage="all", refresh=False, connection=None, benchmark_trace=False):
    """Coordinate stages; single-stage commands use existing local prerequisites."""
    if selected_stage not in STAGES:
        raise ValueError("Unknown pipeline stage")
    if benchmark_trace and selected_stage not in {"all", "evaluation"}:
        raise ValueError("Benchmark trace requires evaluation or all.")
    if refresh and selected_stage not in INGESTION_STAGES:
        raise PipelineInputError("--refresh applies only to ingestion or all.")
    setup_logging(new_run=True)
    root = ROOT
    started, initial_rss = time.perf_counter(), rss_mib()
    counts = dict(files_retrieved=0, records_retrieved=0, cache_hits=0, downloaded_bytes=0)
    completed = {}
    status = "failed"
    try:
        if selected_stage in INGESTION_STAGES:
            from ..ingestion.cloud_connection import connection_scope

            with connection_scope(connection) as cloud:
                before = cloud.metrics.snapshot()
                try:
                    if selected_stage in {"all", "ingestion"}:
                        result = run_ingestion(connection=cloud, refresh=refresh)
                        completed.update({name: "success" for name in result})
                    elif selected_stage == "building-energy":
                        run_building_energy_ingestion(connection=cloud, refresh=refresh)
                        completed[selected_stage] = "success"
                    else:
                        run_energy_market_ingestion(connection=cloud, refresh=refresh)
                        completed[selected_stage] = "success"
                finally:
                    counts = {key: value - before[key] for key, value in cloud.metrics.snapshot().items()}
            check_source_changes(root)

        if selected_stage in {"all", "processing"}:
            with stage("processing", logger=LOG):
                from ..processing import run_processing

                invalidate(root, OUTPUT_STAGES)
                prepared = run_processing(root, require_external=True)
                completed["processing"] = "success"

        if selected_stage in {"all", "training"}:
            with stage("training", logger=LOG):
                from ..training import run_training

                if selected_stage == "training":
                    prepared = load_processed(root)
                invalidate(root, OUTPUT_STAGES[1:])
                trained = run_training(root, prepared)
                completed["training"] = "success"

        if selected_stage in {"all", "evaluation"}:
            with stage("evaluation", logger=LOG):
                from ..evaluation import run_evaluation

                if selected_stage == "evaluation":
                    prepared = load_processed(root)
                    trained = load_trained(root, prepared)
                invalidate(root, ("financial_environmental", "evaluation"))
                options = {"benchmark_trace": True} if benchmark_trace else {}
                run_evaluation(root, prepared, trained, **options)
                completed["evaluation"] = "success"
        status = "success"
    finally:
        elapsed, final_rss = time.perf_counter() - started, rss_mib()
        LOG.info(
            "SUMMARY stage=%s status=%s files_retrieved=%d records_retrieved=%d "
            "cache_hits=%d downloaded_bytes=%d seconds=%.3f RSS_start=%.1f MiB RSS_end=%.1f MiB",
            selected_stage, status, counts["files_retrieved"], counts["records_retrieved"],
            counts["cache_hits"], counts["downloaded_bytes"], elapsed, initial_rss, final_rss,
        )
    return {"status": status, "stages": completed, **counts, "elapsed_seconds": elapsed,
            "rss_start_mib": initial_rss, "rss_end_mib": final_rss,
            "artifact_dir": str(application_dir(root))}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="all", help="Stage to execute (default: all)")
    parser.add_argument("--refresh", action="store_true", help="Force retrieval of requested cached datasets")
    parser.add_argument("--benchmark-trace", action="store_true",
                        help="Save benchmark interval evidence during evaluation")
    args = parser.parse_args(argv)
    if args.refresh and args.stage not in INGESTION_STAGES:
        parser.error("--refresh applies only to ingestion stages or all")
    if args.benchmark_trace and args.stage not in {"evaluation", "all"}:
        parser.error("--benchmark-trace applies only to evaluation or all")
    try:
        options = {"benchmark_trace": True} if args.benchmark_trace else {}
        result = run_pipeline(selected_stage=args.stage, refresh=args.refresh, **options)
    except PipelineInputError as exc:
        # Only print our own controlled local-stage messages, never cloud responses.
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Pipeline failed ({type(exc).__name__}); see the run log for traceback locations.", file=sys.stderr)
        return 1
    print(f"Completed: {', '.join(result['stages'])}" if isinstance(result, dict) else "Completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
