from __future__ import annotations

import logging
import subprocess
import sys

import pytest

from sustainable_building_energy_management.ingestion import (
    cloud_connection as connections,
)
from sustainable_building_energy_management.pipeline import (
    end_to_end_pipeline as pipeline,
)
from sustainable_building_energy_management.utils.exceptions import MissingDataError
from sustainable_building_energy_management.utils.logger import setup_logging


@pytest.fixture(autouse=True)
def isolate_pipeline(tmp_path, monkeypatch):
    # Ingestion checks may invalidate application manifests. Never let a test
    # read, remove or overwrite the real checkout's saved dashboard results.
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline,
        "setup_logging",
        lambda **kwargs: setup_logging(tmp_path / "logs", **kwargs),
    )
    monkeypatch.setattr(connections, "DEFAULT_CACHE", tmp_path / "cache")
    from sustainable_building_energy_management.ingestion import (
        building_energy_ingestion,
        energy_market_ingestion,
    )

    monkeypatch.setattr(building_energy_ingestion, "DEFAULT_CACHE", tmp_path / "cache")
    monkeypatch.setattr(energy_market_ingestion, "DEFAULT_CACHE", tmp_path / "cache")
    yield
    for name in ("etl", "training", "application"):
        logger = logging.getLogger(f"sustainable_building_energy_management.{name}")
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)


@pytest.mark.parametrize(
    "stage,files,records",
    [
        ("building-energy", 34, 0),
        ("energy-market", 0, 8),
        ("ingestion", 34, 8),
        ("all", 34, 8),
    ],
)
def test_pipeline_stages(stage, files, records, cloud, fake_cloud, tmp_path, monkeypatch):
    from sustainable_building_energy_management import evaluation, processing, training

    # The fake cloud contains only tiny ingestion fixtures, not a trainable
    # multi-year dataset. Test real ingestion and cache metrics for `all`, but
    # stub the downstream analytical boundary. Those stages have their own
    # synthetic-data tests and independent orchestration tests.
    downstream = []
    prepared, trained = object(), object()

    def process(root, *, require_external):
        assert root == tmp_path and require_external
        downstream.append("processing")
        return prepared

    def train(root, data):
        assert root == tmp_path and data is prepared
        downstream.append("training")
        return trained

    def evaluate(root, data, models):
        assert root == tmp_path and data is prepared and models is trained
        downstream.append("evaluation")

    monkeypatch.setattr(processing, "run_processing", process)
    monkeypatch.setattr(training, "run_training", train)
    monkeypatch.setattr(evaluation, "run_evaluation", evaluate)
    expected = (["building-energy", "energy-market"] if stage in {"ingestion", "all"}
                else [stage])
    if stage == "all":
        expected += ["processing", "training", "evaluation"]

    result = pipeline.run_pipeline(selected_stage=stage, connection=cloud)
    assert result["status"] == "success"
    assert list(result["stages"]) == expected
    assert result["files_retrieved"] == files
    assert result["records_retrieved"] == records
    assert result["downloaded_bytes"] > 0
    assert result["elapsed_seconds"] > 0 and result["rss_end_mib"] > 0
    assert all(not request.url.path.startswith("/auth/") for request in fake_cloud.calls)
    result = pipeline.run_pipeline(selected_stage=stage, connection=cloud)
    assert list(result["stages"]) == expected
    assert downstream == (["processing", "training", "evaluation"] * 2 if stage == "all" else [])
    assert result["downloaded_bytes"] == 0
    assert result["cache_hits"] == (34 if files else 0) + (2 if records else 0)
    logs = "".join(path.read_text() for path in (tmp_path / "logs").rglob("*.log"))
    assert "SUMMARY" in logs and "PRIVATE" not in logs


@pytest.mark.parametrize("stage", pipeline.STAGES)
def test_cli_independent_stage(stage, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **kwargs: calls.append(kwargs))
    assert pipeline.main(["--stage", stage]) == 0
    assert calls == [{"selected_stage": stage, "refresh": False}]


@pytest.mark.parametrize("stage", ["building-energy", "energy-market", "ingestion", "all"])
def test_cli_refresh_ingestion(stage, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **kwargs: calls.append(kwargs))
    assert pipeline.main(["--stage", stage, "--refresh"]) == 0
    assert calls == [{"selected_stage": stage, "refresh": True}]


@pytest.mark.parametrize("stage", ["processing", "training", "evaluation"])
def test_cli_rejects_refresh_without_ingestion(stage, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **kwargs: calls.append(kwargs))
    with pytest.raises(SystemExit) as exc:
        pipeline.main(["--stage", stage, "--refresh"])
    assert exc.value.code == 2
    assert "--refresh applies only to ingestion stages or all" in capsys.readouterr().err
    assert calls == []


def test_failure_propagation_logging_and_exit_status(
    cloud, fake_cloud, tmp_path, monkeypatch
):
    fake_cloud.files.clear()
    with pytest.raises(MissingDataError):
        pipeline.run_pipeline(selected_stage="ingestion", connection=cloud)
    logs = "".join(path.read_text() for path in (tmp_path / "logs").rglob("*.log"))
    assert logs.count("FAILED building-energy") == 1
    assert "status=failed" in logs
    monkeypatch.setattr(connections, "CloudConnection", lambda: cloud)
    assert pipeline.main(["--stage", "building-energy"]) == 1


def test_complete_pipeline_offline_after_warmup(cloud, fake_cloud, reader_environment):
    pipeline.run_pipeline(selected_stage="ingestion", connection=cloud)
    reader_environment.clear()
    # Keep only source identity; no key, reader credentials, or network transport.
    reader_environment["SUPABASE_URL"] = "https://test.supabase.co"
    result = pipeline.run_pipeline(selected_stage="ingestion")
    assert result["cache_hits"] == 36 and result["downloaded_bytes"] == 0


def test_import_and_cli_help_have_no_network_side_effects():
    code = """
import httpx
def forbidden(*args, **kwargs):
    raise AssertionError('unexpected network client')
httpx.Client = forbidden
from sustainable_building_energy_management.pipeline.end_to_end_pipeline import main
main(['--help'])
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert "building-energy" in completed.stdout and "--refresh" in completed.stdout


def test_single_stage_functions_are_independently_callable(cloud):
    assert len(pipeline.run_building_energy_ingestion(connection=cloud)) == 34
    assert len(pipeline.run_energy_market_ingestion(connection=cloud)) == 2
