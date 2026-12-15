"""Offline checks for the fixed training methods (no cloud or notebooks needed)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sustainable_building_energy_management.processing import feature_engineering as fe
from sustainable_building_energy_management.processing import data_preprocessing as pre
from sustainable_building_energy_management.training import forecasting as fc
from sustainable_building_energy_management.training import anomaly_detection as ad


@pytest.fixture(scope="module")
def prepared():
    index = fe.grid("2021-10-01", "2024-01-01")
    rng = np.random.default_rng(42)
    local = index.tz_convert(pre.TZ)
    daylight = (local.hour >= 7) & (local.hour < 19)
    irradiance = np.maximum(0, np.sin((local.hour + local.minute / 60 - 7) * np.pi / 12)) * 600
    irradiance = np.where(daylight, irradiance, 0.)
    raw = pd.DataFrame(index=index)
    work = (local.dayofweek < 5) & daylight
    for target, scale in [("office_kw", 8), ("ventilation_kw", 6), ("lobby_kw", 3)]:
        raw[target] = scale * (.4 + work.astype(float)) + rng.uniform(0, .6, len(index))
    raw["pv_kw"] = irradiance * (.08 + rng.uniform(0, .005, len(index)))
    sparse = index < fe.utc("2022-04-01")
    raw.loc[sparse & (np.arange(len(index)) % 8 != 0), pre.TARGETS] = np.nan
    raw["temperature_c"] = 15.
    raw["irradiance_wm2"] = irradiance
    raw["pv_irradiance_wm2"] = irradiance
    raw["solar_daylight"] = daylight
    raw["solar_elevation_deg"] = np.where(daylight, 20., -20.)
    raw["pv_weather_ok"] = True
    raw["irradiance_night_conflict"] = False
    raw["irradiance_flatline"] = False
    quality = []
    for t in pre.TARGETS:
        valid = raw[t].notna()
        quality.append(pd.DataFrame(dict(timestamp=index, target=t, operational_ok=valid.to_numpy(),
            accounting_ok=valid.to_numpy(), development_ok=(valid & (index < fc.TEST_START)).to_numpy(),
            material_negative=False, raw_count=3, sparse_raw=False, publisher_issue=False,
            raw_corrected_disagreement=False)))
    quality = pd.concat(quality, ignore_index=True)
    return dict(raw_panel=raw, quality=quality, **fe.prepare_features(raw, quality))


def test_pv_night_and_missing_weather():
    index = fe.grid("2023-01-01", "2023-01-02")[:3]
    x = pd.DataFrame({"irradiance_wm2": [0., 200., 400.]})
    model = LinearRegression(positive=True).fit(x, [2., 12., 22.])
    weather = pd.DataFrame({"irradiance_wm2": [0., np.nan, 200.]}, index=index)
    result = fc.predict_pv({"model": model}, index, weather)
    np.testing.assert_allclose(result.pred, [0., np.nan, 12.], equal_nan=True)


def test_matched_cutoff_ties():
    values = np.array([1., 2., 2., 3., 4.])
    cutoff = ad.matched_cutoff(values, 10, .2)
    assert (values > cutoff).sum() == 2
    assert ad.matched_cutoff([], 10, .1) is None


@pytest.fixture(scope="module")
def replay(prepared):
    return fc.fit_forecasts(prepared)


def test_forecasts(prepared, replay):
    result = replay
    selected = result["selected"]
    assert len(result["bundles"]["office_kw"]) == 24
    assert len(result["bundles"]["lobby_kw"]) == 5
    assert len(result["bundles"]["pv_kw"]) == 3
    assert not result["bundles"]["ventilation_kw"]
    assert selected.loc[selected.split.eq("test")].groupby("target").size().eq(35040).all()
    assert (result["training_coverage"].latest_train_interval_end <= result["training_coverage"].cutoff).all()
    assert result["bundles"]["office_kw"]["2023-01-01"]["model"].get_params()["iterations"] == 285
    assert result["bundles"]["lobby_kw"]["2023-01-01"]["model"].get_params()["n_estimators"] == 48
    index = fe.grid("2023-03-26", "2023-03-27")
    for target in ("office_kw", "lobby_kw"):
        key = "2023-03-01" if target == "office_kw" else "2023-01-01"
        prediction = fc.predict_policy(result["bundles"][target][key], prepared["feature_data"][target][0].loc[index])
        saved = selected.loc[selected.target.eq(target)].set_index("timestamp").loc[index, "expected_kw"]
        np.testing.assert_allclose(prediction.pred, saved, atol=1e-8)
    ventilation = selected.loc[selected.target.eq("ventilation_kw")].set_index("timestamp")
    lags = fe.weekly_lags(prepared["signals"].ventilation_kw.clip(lower=0), ventilation.index)
    np.testing.assert_allclose(ventilation.expected_kw, lags.median(axis=1).where(lags.count(axis=1) >= 2), equal_nan=True)


def test_anomalies(prepared, replay):
    result = ad.fit_anomalies(prepared, replay)
    alerts = result["alerts"]
    assert result["configuration"]["choices"] == {"office_kw": "Contextual Q99", "ventilation_kw": "Global quantile (matched alert rate)", "lobby_kw": "DBSCAN", "pv_kw": "DBSCAN"}
    assert set(result["configuration"]["impact_assets"]) == set(pre.TARGETS)
    assert alerts.groupby("target").size().eq(35040).all()
    assert not (alerts.alert & ~alerts.detector_active).any()
    for t in pre.TARGETS:
        frame = result["frames"][t].loc[ad.TEST:].iloc[:192].copy()
        state = result["states"][t]
        expected = ad.predict_one(frame, t, state, state["method"])
        pd.testing.assert_series_equal(ad.detect_selected(frame, state).member, expected, check_names=False)
        before = ad.detect_selected(frame, state).iloc[:96]
        frame.iloc[96:, frame.columns.get_loc("actual_kw")] += 1000
        pd.testing.assert_frame_equal(before, ad.detect_selected(frame, state).iloc[:96])
        cal = result["frames"][t].loc[ad.CAL:ad.VAL-pre.STEP]
        cal = cal.loc[cal.decision_available_at <= ad.VAL]
        baseline = ad.predict_one(cal, t, state, "Quantile baseline")
        chosen = ad.predict_one(cal, t, state, state["method"])
        assert chosen.sum() <= baseline.sum()
    pd.testing.assert_frame_equal(result["impact"], alerts[ad.impact_columns])


@pytest.mark.skipif(os.environ.get("CHECK_NOTEBOOK_PARITY") != "1", reason="Optional real-data comparison")
def test_real_notebook_parity():
    from sustainable_building_energy_management.processing import prepare_data
    root = Path.cwd()
    p = prepare_data(root / "data/cache", require_external=True)
    f = fc.fit_forecasts(p)
    a = ad.fit_anomalies(p, f)
    runs = root / "artifacts/notebook_runs"
    for table, filename in [(f["selected"], runs / "ml_forecasting/anomaly_input.parquet"),
                            (a["impact"], runs / "anomaly_detection/impact_input.parquet")]:
        saved = pd.read_parquet(filename)
        sort = lambda df: df.sort_values(["target", "timestamp"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(sort(table)[saved.columns], sort(saved), check_dtype=False, atol=2e-4, rtol=1e-5)


def test_manifest_publication(tmp_path):
    from sustainable_building_energy_management.training import publish_stage
    from sustainable_building_energy_management.processing.data_preprocessing import sha256
    import joblib
    stage = tmp_path / 'artifacts/application_runs/forecasting'
    manifest = publish_stage(stage, {'example.csv': pd.DataFrame({'value':[1, 2]})},
                             {'configuration.json': {'seed':42}}, {'model.joblib': {'seed':42}})
    assert manifest['status'] == 'complete'
    assert all(sha256(stage / name) == digest for name, digest in manifest['artifacts'].items())
    assert joblib.load(stage / 'model.joblib') == {'seed':42}
    with pytest.raises(TypeError):
        publish_stage(stage, {}, {'configuration.json': {'bad': object()}}, {})
    assert not (stage / 'manifest.json').exists()
