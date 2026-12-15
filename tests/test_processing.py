"""Offline tests for the processing stage. No Supabase credentials needed."""

import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml

from sustainable_building_energy_management.processing import prepare_data, align_external_factors
from sustainable_building_energy_management.processing import data_preprocessing as pre
from sustainable_building_energy_management.processing import data_validation as val
from sustainable_building_energy_management.processing import feature_engineering as fe


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """A tiny local source cache with the same filenames as ingestion."""
    root = tmp_path_factory.mktemp("processing_cache")
    honda = root / "honda"
    files = pre.cache_files(honda)
    for path in pre.required_files(files):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    # Several historical and evaluation quarters; gaps are deliberate.
    quarters = pd.to_datetime([
        "2020-12-01 10:00", "2022-01-03 10:00", "2022-01-03 10:15",
        "2022-01-03 10:30", "2022-01-03 10:45", "2023-02-01 10:00",
        "2023-02-01 10:15", "2023-02-01 10:30",
    ], utc=True)
    for target, (meter, _, _, _) in pre.METERS.items():
        sign = -1 if target == "pv_kw" else 1
        values = np.array([1000, 1000, -50, -200, 1000, 1000, 1000, 1000], dtype=float)
        if target != "office_kw":
            values[2:4] = 1000
        times = quarters.repeat(3) + pd.to_timedelta(np.tile([0, 300, 600], len(quarters)), unit="s")
        power = np.repeat(values * sign, 3)
        # Only one finite reading in the last quarter: sparse but operational.
        power[-2:] = np.nan
        pd.DataFrame({"datetime_utc": times, meter + ".P": power}).to_csv(files["raw"][target], index=False)
        corrected = values.copy()
        if target == "office_kw":
            corrected[4] = 3000  # raw/corrected disagreement
        pd.DataFrame({"datetime_utc": quarters, meter + ".P": corrected * sign}).to_csv(
            files["corrected"][target], index=False)
        pd.DataFrame({"datetime_utc": quarters, meter + ".W": np.arange(len(quarters))}).to_csv(
            files["counters"][target], index=False)
    for meter, path in files["validation"].items():
        pd.DataFrame({"datetime_utc": quarters, meter + ".P": 0.}).to_csv(path, index=False)
    pd.DataFrame({"datetime_utc": quarters, "WeatherStation.Weather.Ta": 10.,
                  "WeatherStation.Weather.Igm": 300.}).to_csv(files["weather"], index=False)
    pd.DataFrame({"datetime_utc": quarters, "total": 4000., "PV": -1000., "CHP": -500.}).to_csv(files["site"], index=False)
    issue_time = quarters[5]
    issue = {"one": {"time_start": issue_time.isoformat(), "time_end": (issue_time + pre.STEP).isoformat(),
                     "reference": "H2.T.Z30.P", "reason": "test issue"}}
    with zipfile.ZipFile(files["issues"], "w") as archive:
        archive.writestr("H2.T.Z30_issues_test.yaml", yaml.safe_dump(issue))
    files["metadata"].write_text("Synthetic test cache", encoding="utf-8")
    manifest = {"files": {p.relative_to(honda).as_posix(): {"size": p.stat().st_size, "sha256": pre.sha256(p)}
                          for p in pre.required_files(files)}}
    (honda / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def prepared(cache):
    return prepare_data(cache)


def test_measurements_and_quality(prepared):
    raw = prepared["raw_panel"]
    quality = prepared["quality"]
    assert raw.index.equals(pre.GRID)
    assert len(quality) == len(pre.GRID) * 4
    assert raw.loc["2022-01-03 10:00:00+00:00", "pv_kw"] == 1
    assert raw.loc["2022-01-03 10:00:00+00:00", "net_kw"] == 4
    assert raw.loc["2022-01-03 10:00:00+00:00", "site_pv_kw"] == 1
    assert raw.loc["2022-01-03 10:00:00+00:00", "chp_kw"] == .5
    office = prepared["flags"]["office_kw"]
    assert office.loc["2022-01-03 10:15:00+00:00", "operational_ok"]
    assert office.loc["2022-01-03 10:30:00+00:00", "material_negative"]
    assert not office.loc["2022-01-03 10:30:00+00:00", "operational_ok"]
    assert office.loc["2022-01-03 10:45:00+00:00", "raw_corrected_disagreement"]
    assert office.loc["2023-02-01 10:00:00+00:00", "publisher_issue"]
    assert not office.loc["2023-02-01 10:00:00+00:00", "accounting_ok"]
    assert office.loc["2023-02-01 10:30:00+00:00", "sparse_raw"]
    assert office.loc["2023-02-01 10:30:00+00:00", "operational_ok"]
    assert not office.loc["2023-02-01 10:30:00+00:00", "development_ok"]
    assert pd.isna(prepared["signals"].loc["2020-12-01 10:00:00+00:00", "pv_kw"])
    assert prepared["signals"].loc["2022-01-03 10:15:00+00:00", "office_kw"] == -.05
    assert prepared["actual"].loc["2022-01-03 10:15:00+00:00", "office_kw"] == 0
    assert prepared["external_coverage"].Status.eq("Missing cache or metadata").all()


def test_weather_screen():
    index = pd.date_range("2023-06-15 00:00", periods=96, freq="15min", tz="UTC")
    sunlight = pre.solar_elevation(index).gt(0)
    values = pd.Series(0., index=index)
    values.loc[sunlight] = 100.
    values.iloc[0] = 50.  # invalid positive irradiance at geometric night
    screened = pre.screen_irradiance(values)
    assert screened.irradiance_night_conflict.iloc[0]
    assert not screened.pv_weather_ok.iloc[0]
    assert screened.pv_irradiance_wm2.iloc[1] == 0
    first_day = np.flatnonzero(sunlight)[0]
    assert not screened.irradiance_flatline.iloc[first_day:first_day+7].any()
    assert screened.irradiance_flatline.iloc[first_day+7]
    assert pd.isna(screened.pv_irradiance_wm2.iloc[first_day+7])


def test_feature_order_and_future_leakage(prepared):
    features = prepared["features"]
    assert len(features["office_kw"]) == 12
    assert len(features["lobby_kw"]) == 45
    assert features["ventilation_kw"] == ["lag_7d", "lag_14d", "lag_21d", "lag_28d"]
    assert features["pv_kw"] == ["irradiance_wm2"]
    for start, end, size in [("2023-01-01", "2023-01-02", 96),
                             ("2023-03-26", "2023-03-27", 92),
                             ("2023-10-29", "2023-10-30", 100)]:
        ix = fe.grid(start, end)
        issue = fe.origins(ix)[0]
        assert len(ix) == size and fe.origins(ix).nunique() == 1
        # Dense deterministic history makes the test sensitive to leaked values.
        y = pd.Series(np.arange(len(pre.GRID), dtype=float), index=pre.GRID)
        changed = y.copy()
        changed.loc[changed.index + pre.STEP > issue] = -999999
        a, groups = fe.make_features(y, ix)
        b, _ = fe.make_features(changed, ix)
        pd.testing.assert_frame_equal(a, b)
        assert list(c for g in fe.LOBBY_GROUPS for c in groups[g]) == features["lobby_kw"]
        assert a.dtypes.eq(np.dtype("float32")).all()
        changed = y.copy()
        changed.loc[changed.index >= ix[0]] = -999999
        pd.testing.assert_frame_equal(fe.weekly_lags(y, ix), fe.weekly_lags(changed, ix))


def test_source_checks(cache):
    files = pre.cache_files(cache / "honda")
    path = files["metadata"]
    original = path.read_bytes()
    try:
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="Missing or changed cache file"):
            val.verify_cache(cache / "honda")
    finally:
        path.write_bytes(original)
    assert len(val.verify_cache(cache / "honda")) == 24
    with pytest.raises(FileNotFoundError):
        val.validate_external_cache(cache / "external", required=True)


def test_external_alignment():
    index = pd.date_range("2023-01-01", periods=8, freq="15min", tz="UTC")
    external = {"electricity_prices": pd.DataFrame({"timestamp": index[::4][:1], "price_eur_kwh": [-.02]}),
                "carbon_intensity": pd.DataFrame({"timestamp": index[:7], "carbon_kg_kwh": [.3]*7})}
    result = align_external_factors(index, external)
    assert result.price_eur_kwh.iloc[:4].eq(-.02).all()
    assert result.price_eur_kwh.iloc[4:].isna().all()
    assert pd.isna(result.carbon_kg_kwh.iloc[-1])


@pytest.mark.skipif(os.environ.get("CHECK_NOTEBOOK_PARITY") != "1",
                    reason="Optional comparison on the real local cache and notebook artifacts")
def test_real_notebook_parity():
    """Run from the project root after Notebook 01, using the same cache."""
    project = Path.cwd()
    stage = project / "artifacts/notebook_runs/eda"
    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    result = prepare_data(project / "data/cache")
    for path, digest in result["source_hashes"].items():
        if manifest["source_sha256"].get(path.relative_to(project).as_posix()) != digest:
            raise AssertionError(f"Different source data from the saved notebook: {path.name}")
    for filename, key in [("raw_panel.parquet", "raw_panel"),
                          ("corrected_panel.parquet", "corrected_panel"),
                          ("quality.parquet", "quality"),
                          ("issue_annotations.parquet", "issue_annotations")]:
        path = stage / filename
        assert pre.sha256(path) == manifest["artifacts"][filename]
        pd.testing.assert_frame_equal(pd.read_parquet(path), result[key], check_freq=False)


def test_application_artifacts(cache, tmp_path, monkeypatch):
    """Check application-only output paths and manifest publication.

    Use a simple stand-in writer to test publication even without PyArrow.
    The separate Parquet test checks actual serialization when available.
    """
    import shutil
    from sustainable_building_energy_management.processing import run_processing

    shutil.copytree(cache, tmp_path / "data/cache")
    notebook_dir = tmp_path / "artifacts/notebook_runs/eda"
    notebook_dir.mkdir(parents=True)
    marker = notebook_dir / "manifest.json"
    marker.write_text("original notebook file", encoding="utf-8")

    def stand_in_writer(frame, path, *, index):
        Path(path).write_text(f"test table {frame.shape}, index={index}", encoding="utf-8")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", stand_in_writer)
    result = run_processing(tmp_path, require_external=False)
    folder = tmp_path / "artifacts/application_runs/processing"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert result["artifact_dir"] == folder
    assert manifest["status"] == "complete"
    assert manifest["rows_per_panel"] == len(pre.GRID)
    assert len(manifest["artifacts"]) == 14
    for name, digest in manifest["artifacts"].items():
        assert pre.sha256(folder / name) == digest
    assert marker.read_text() == "original notebook file"
    assert all(path.startswith("data/cache/honda/") for path in manifest["source_sha256"])
    assert not (folder / "external_factors.parquet").exists()

    def broken_writer(*args, **kwargs):
        raise OSError("simulated write error")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_writer)
    with pytest.raises(OSError, match="simulated write error"):
        run_processing(tmp_path, require_external=False)
    assert not (folder / "manifest.json").exists()
    assert marker.read_text() == "original notebook file"


def test_parquet_roundtrip(cache, tmp_path):
    pytest.importorskip("pyarrow")
    import shutil
    from sustainable_building_energy_management.processing import run_processing

    shutil.copytree(cache, tmp_path / "data/cache")
    external_dir = tmp_path / "data/cache/external"
    external_dir.mkdir()
    for name, column, index, values in [
        ("electricity_prices", "price_eur_kwh", pre.EVALUATION[::4][:1], [-.02]),
        ("carbon_intensity", "carbon_kg_kwh", pre.EVALUATION[:3], [.3, .3, .3]),
    ]:
        frame = pd.DataFrame({"timestamp": index, column: values})
        path = external_dir / f"{name}_full.parquet"
        frame.to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps({
            "size": path.stat().st_size, "sha256": pre.sha256(path), "rows": len(frame)}))
    result = run_processing(tmp_path)
    folder = result["artifact_dir"]
    for name, key in [("raw_panel.parquet", "raw_panel"),
                      ("corrected_panel.parquet", "corrected_panel"),
                      ("quality.parquet", "quality"),
                      ("signals.parquet", "signals")]:
        # Parquet may not restore the optional DatetimeIndex frequency attribute.
        pd.testing.assert_frame_equal(pd.read_parquet(folder / name), result[key], check_freq=False)
    factors = pd.read_parquet(folder / "external_factors.parquet")
    assert factors.price_eur_kwh.iloc[:4].eq(-.02).all()
    assert factors.price_eur_kwh.iloc[4:].isna().all()
    assert factors.carbon_kg_kwh.iloc[3:].isna().all()
