"""Fixed model specifications and application artifact publication."""
import json
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from ..processing import _reproducibility_metadata
from ..processing.data_preprocessing import TZ, FREQ, TARGETS, sha256


def publish_stage(stage, tables, configurations, models, **metadata):
    """Write files in a temporary directory, then publish the manifest last."""
    stage = Path(stage)
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "manifest.json").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=stage) as directory:
        temporary = Path(directory)
        for name, table in tables.items():
            if name.endswith(".parquet"):
                table.to_parquet(temporary / name, index=False)
            else:
                table.to_csv(temporary / name, index=False)
        for name, config in configurations.items():
            (temporary / name).write_text(json.dumps(config, indent=2), encoding="utf-8")
        for name, state in models.items():
            joblib.dump(state, temporary / name, compress=3)
        manifest = dict(stage=stage.name, status="complete", created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                        timezone="UTC", local_timezone=TZ, frequency=FREQ, targets=TARGETS,
                        artifacts={p.name: sha256(p) for p in temporary.iterdir()},
                        reproducibility=_reproducibility_metadata(), **metadata)
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for path in temporary.iterdir():
            if path.name != "manifest.json":
                os.replace(path, stage / path.name)
        os.replace(temporary / "manifest.json", stage / "manifest.json")
    return manifest


def run_training(project_root, prepared):
    """Called by the future pipeline, after run_processing."""
    from .forecasting import run_forecasting
    from .anomaly_detection import run_anomaly_detection
    # Invalidate the dependent stage before a rerun of forecasting.
    (Path(project_root) / "artifacts/application_runs/anomaly_detection/manifest.json").unlink(missing_ok=True)
    forecasts = run_forecasting(project_root, prepared)
    anomalies = run_anomaly_detection(project_root, prepared, forecasts)
    return {"forecasting": forecasts, "anomaly_detection": anomalies}


__all__ = ["run_training"]
