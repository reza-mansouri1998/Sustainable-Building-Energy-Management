"""Streamlit smoke, interaction and artifact-integrity tests.

Run from the project root: python -m pytest tests/test_app.py -v
Successful-page tests require completed application artifacts. Error-path tests
use isolated temporary files. No test trains models or refreshes source data.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
RUNS = ROOT / "artifacts" / "application_runs"
TARGETS = ("office_kw", "ventilation_kw", "lobby_kw", "pv_kw")
STAGES = (
    "processing", "forecasting", "anomaly_detection",
    "financial_environmental", "evaluation",
)


def start_app(path=APP):
    return AppTest.from_file(str(path), default_timeout=60).run()


def assert_healthy(app):
    assert not app.exception, [item.value for item in app.exception]
    assert not app.error, [item.value for item in app.error]


def open_page(page):
    app = start_app()
    assert_healthy(app)
    if page != "Overview":
        app.sidebar.radio[0].set_value(page).run()
        assert_healthy(app)
    return app


def metrics(app):
    return {item.label: item.value for item in app.metric}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Dashboard smoke tests -----------------------------------------------------

@pytest.mark.parametrize("page, heading", [
    ("Overview", "Energy at a glance"),
    ("Forecasting", "Expected electricity behaviour"),
    ("Anomalies", "Unusual energy behaviour"),
    ("Impact", "Financial and environmental impact"),
    ("Evaluation", "How well does the system work?"),
])
def test_dashboard_page(page, heading):
    app = open_page(page)

    assert app.sidebar.radio[0].value == page
    assert heading in [item.value for item in app.header]
    assert len(app.metric) >= 3


# Displayed results and interactions ---------------------------------------


def test_overview_kpis_match_artifacts():
    app = open_page("Overview")
    summary = read_json(RUNS / "evaluation" / "evaluation_summary.json")
    counts = pd.read_csv(RUNS / "anomaly_detection" / "historical_summary.csv")
    displayed = metrics(app)

    assert displayed["Potential grid electricity reduction"] == (
        f"{summary['potential_grid_import_reduction_kwh']:,.1f} kWh"
    )
    assert displayed["Estimated wholesale cost impact"] == f"€{summary['wholesale_cost_eur']:,.2f}"
    assert displayed["Estimated CO₂ impact"] == f"{summary['grid_associated_co2_kg']:,.1f} kg"
    assert displayed["Unusual energy events"] == f"{counts.events.sum():,.0f}"
    assert displayed["Usable data for impact estimates"] == f"{summary['coverage'] * 100:.1f}%"


def test_forecasting_system_selection():
    app = open_page("Forecasting")
    expected = pd.read_csv(RUNS / "evaluation" / "forecast_evaluation.csv").set_index("target")

    for target in TARGETS:
        app.selectbox(key="forecast_system").set_value(target).run()
        assert_healthy(app)
        assert app.selectbox(key="forecast_system").value == target
        row = expected.loc[target]
        displayed = metrics(app)
        assert displayed["Average absolute error (MAE)"] == f"{row.mae_kw:,.2f} kW"
        assert displayed["Root mean square error"] == f"{row.rmse_kw:,.2f} kW"
        assert displayed["R² score"] == f"{row.r2:,.3f}"
        assert displayed["Forecast coverage"] == f"{row.coverage * 100:.1f}%"

    app.checkbox(key="forecast_baseline").set_value(True).run()
    assert_healthy(app)
    assert app.checkbox(key="forecast_baseline").value is True


def test_anomaly_system_and_date_selection():
    app = open_page("Anomalies")
    expected = pd.read_csv(RUNS / "evaluation" / "anomaly_evaluation.csv").set_index("target")

    for target in TARGETS:
        app.selectbox(key="anomaly_system").set_value(target).run()
        assert_healthy(app)
        assert app.selectbox(key="anomaly_system").value == target
        row = expected.loc[target]
        displayed = metrics(app)
        assert displayed["Historical events"] == f"{row.events:,.0f}"
        assert displayed["Flagged intervals"] == f"{row.flagged:,.0f}"

    # Select one day with an actual alert and check the filtered count.
    target = "office_kw"
    app.selectbox(key="anomaly_system").set_value(target).run()
    assert_healthy(app)
    zone = read_json(RUNS / "processing" / "manifest.json")["local_timezone"]
    frame = pd.read_parquet(
        RUNS / "anomaly_detection" / "anomaly_results.parquet",
        columns=["timestamp", "target", "alert"],
    )
    frame = frame.loc[frame.target.eq(target)].copy()
    frame["local_date"] = pd.to_datetime(frame.timestamp, utc=True).dt.tz_convert(zone).dt.date
    day = frame.loc[frame.alert, "local_date"].max()
    assert pd.notna(day), "Expected at least one Office alert in the saved historical study."
    count = int(frame.loc[frame.local_date.eq(day), "alert"].sum())

    app.date_input(key=f"anomaly_dates_{target}").set_value((day, day)).run()
    assert_healthy(app)
    assert tuple(app.date_input(key=f"anomaly_dates_{target}").value) == (day, day)
    assert any(
        item.value.startswith(f"{count:,} flagged intervals in the selected window.")
        for item in app.caption
    )


def test_evaluation_period_selection():
    app = open_page("Evaluation")
    expected = pd.read_csv(RUNS / "evaluation" / "classification_overall.csv").set_index("phase")

    for phase in ("development", "retrospective"):
        app.radio(key="eval_phase").set_value(phase).run()
        assert_healthy(app)
        assert app.radio(key="eval_phase").value == phase
        row = expected.loc[phase]
        displayed = metrics(app)
        for label, field in (("Accuracy", "accuracy"), ("Precision", "precision"),
                             ("Recall", "recall"), ("F1-score", "f1")):
            assert displayed[label] == f"{row[field] * 100:.2f}%"
        for label, field in (("Correct normal", "TN"), ("False alarms", "FP"),
                             ("Missed anomalies", "FN"), ("Correct anomalies", "TP")):
            assert displayed[label] == f"{row[field]:,.0f}"


# Error handling: never modify the real application artifacts ---------------


@pytest.fixture
def isolated_app(tmp_path):
    path = tmp_path / "app.py"
    shutil.copyfile(APP, path)
    return path


@pytest.fixture
def isolated_manifests(isolated_app):
    """Minimal synthetic receipt chain for testing rejection paths only."""
    runs = isolated_app.parent / "artifacts" / "application_runs"
    hashes = {}
    for stage in STAGES:
        directory = runs / stage
        directory.mkdir(parents=True)
        name = "evaluation_summary.json" if stage == "evaluation" else "placeholder.json"
        artifact = directory / name
        artifact.write_bytes(b"{}")
        receipt = {
            "stage": stage,
            "status": "complete",
            "artifacts": {name: hashlib.sha256(artifact.read_bytes()).hexdigest()},
        }
        if stage in ("forecasting", "anomaly_detection"):
            receipt["processing_manifest_sha256"] = hashes["processing"]
        if stage == "anomaly_detection":
            receipt["forecast_manifest_sha256"] = hashes["forecasting"]
        if stage in ("financial_environmental", "evaluation"):
            receipt["upstream_manifest_sha256"] = hashes.copy()
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps(receipt), encoding="utf-8")
        hashes[stage] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return isolated_app, runs


def assert_load_error(app, detail):
    assert not app.exception, [item.value for item in app.exception]
    assert len(app.error) == 1
    assert "cannot load a consistent set of application results" in app.error[0].value
    assert any(detail in item.value for item in app.caption)
    assert not app.metric


def test_missing_artifacts(isolated_app):
    app = start_app(isolated_app)
    assert_load_error(app, "manifest.json")


def test_invalid_artifact_checksum(isolated_manifests):
    path, runs = isolated_manifests
    # Modify only the temporary summary, leaving its recorded hash unchanged.
    (runs / "evaluation" / "evaluation_summary.json").write_bytes(b'{"changed": true}')
    app = start_app(path)
    assert_load_error(app, "Artifact checksum mismatch: evaluation_summary.json")


def test_stale_manifest_lineage(isolated_manifests):
    path, runs = isolated_manifests
    # The receipt remains valid JSON but its upstream fingerprint changes.
    manifest = runs / "processing" / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    app = start_app(path)
    assert_load_error(app, "Processing, forecasting and anomaly results belong to different runs")
