"""Selected energy references from Notebook 02; no model search or plotting.

Historical replay only: office is updated monthly, lobby is fixed per fold,
ventilation uses previous weekly slots, and PV uses delayed measured weather.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from ..processing.data_preprocessing import (TZ, STEP, TARGETS, METERS, PV_WEATHER_SCREEN, sha256)
from ..processing.feature_engineering import (utc, grid, origins, cutoff, profile_key, weekly_lags,
    make_features, BASE_INPUTS, WEATHER_DELAY, fit_profile, transform, training_mask, fit_office_imputation)
from . import publish_stage

SEED, JOBS = 42, 2
FOLDS = [("Winter", "2022-01-01", "2022-04-01"),
         ("Spring", "2022-04-01", "2022-07-01"),
         ("Summer", "2022-07-01", "2022-10-01"),
         ("Autumn", "2022-10-01", "2023-01-01")]
DETECTOR_START = utc("2022-04-01")
CAL_START, DET_VAL_START = utc("2022-07-01"), utc("2022-10-01")
TEST_START, TEST_END = utc("2023-01-01"), utc("2024-01-01")

forecast_columns = ["timestamp","issue_time","interval_end","target","model","variant","forecast_source",
                    "expected_kw","primary_available","missing_features","structural_missing_features","hours_since_measurement",
                    "daylight","solar_daylight","solar_elevation_deg","pv_weather_ok","irradiance_night_conflict","irradiance_flatline","raw_irradiance_wm2","irradiance_wm2","issued_weather_available","unit","sensor_id","split","reference_type",
                    "reference_available_time","decision_available_at"]

# Reference specifications fixed before retrospective evaluation.
CHOICES = {"office_kw": "Reduced CatBoost", "ventilation_kw": "Four-week local-slot median",
           "lobby_kw": "Extra Trees · all · fixed", "pv_kw": "Irradiance-only linear regression"}
PARAMS = {"office_kw": dict(iterations=285, learning_rate=.07, depth=7, l2_leaf_reg=6),
          "lobby_kw": dict(n_estimators=48, max_depth=20, min_samples_leaf=3, max_features=.9),
          "ventilation_kw": {"minimum_valid_lags": 2}, "pv_kw": {"positive": True}}
UPDATE = {"office_kw": "monthly", "ventilation_kw": "rolling history", "lobby_kw": "fixed per fold / 2023",
          "pv_kw": "fixed from July 2022"}

def prediction_frame(index, power, missing, route):
    return pd.DataFrame({"pred": power, "missing_features": missing,
                         "structural_missing_features": 0, "route": route}, index=index)

def predict_policy(bundle, x):
    columns = bundle["columns"]
    power = bundle["model"].predict(transform(bundle, x))
    support = [c for c in columns if (c in BASE_INPUTS or c.startswith(
        ("lag_", "mean_preissue_", "daily_profile", "latest_completed"))) and not c.endswith("_count")]
    fallback = ~x[support].notna().any(axis=1).to_numpy()
    if fallback.any():
        profile = bundle["profile"].reindex(profile_key(x.index)).set_axis(x.index).fillna(bundle["median"])
        power[fallback] = x.seasonal_mean.fillna(profile).to_numpy()[fallback]
    missing = x[columns].isna().sum(axis=1).to_numpy()
    route = np.where(fallback, "statistical_fallback", np.where(missing, "partial_features", "complete_features"))
    return prediction_frame(x.index, np.maximum(power, 0), missing, route)

def predict_pv(bundle, index, weather):
    irradiance = weather.irradiance_wm2.reindex(index)
    valid = irradiance.notna()
    power = pd.Series(np.nan, index=index)
    if valid.any():
        power.loc[valid] = np.maximum(0, bundle["model"].predict(irradiance.loc[valid].to_frame("irradiance_wm2")))
    power.loc[irradiance.eq(0)] = 0.
    route = np.where(valid, "observed_weather", "invalid_or_missing_weather")
    return prediction_frame(index, power, (~valid).astype(int), route)

def fit_forecasts(prepared):
    """Fit fixed reference specifications and return predictions and fitted states.

    Use the in-memory output of processing.run_processing. The weekly baseline
    is kept solely for evaluation. No hyperparameter search is repeated.
    """
    flags = prepared["flags"]
    signals = prepared["signals"]
    actual = prepared["actual"]
    weather = prepared["weather"]
    feature_data = prepared["feature_data"]
    features = prepared["features"]
    bundles = {target: {} for target in TARGETS}
    training_rows = []

    def fit_policy(target, start):
        x, _ = feature_data[target]
        mask = training_mask(signals, flags, target, start, adaptive=(target == "office_kw"))
        train, y = x.loc[mask], signals[target].loc[mask]
        assert len(y)>100 and (y.index+STEP<=cutoff(start)).all()
        profile, median = fit_profile(y)
        columns = features[target]
        bundle = dict(columns=columns, profile=profile, median=median, imputation=None,
                      cutoff=cutoff(start), train_start=y.index.min(), train_end=y.index.max()+STEP,
                      n_train=len(y), available_rows=len(y))
        if target == "office_kw":
            bundle["imputation"] = fit_office_imputation(train, columns)
            model = CatBoostRegressor(**PARAMS[target], verbose=False, allow_writing_files=False,
                                      thread_count=JOBS, random_seed=SEED)
        else:
            model = ExtraTreesRegressor(**PARAMS[target], n_jobs=JOBS, random_state=SEED)
        before = perf_counter()
        with threadpool_limits(limits=JOBS):
            bundle["model"] = model.fit(transform(bundle, train), y.to_numpy())
        training_rows.append(dict(target=target, model=CHOICES[target], first_target_day=start,
                                  cutoff=bundle["cutoff"], latest_train_interval_end=bundle["train_end"],
                                  n_train=len(y), available_rows=len(y), train_s=perf_counter()-before))
        return bundle

    def fit_pv(start):
        # The final PV model is fitted once using observations known before July 2022.
        end = utc(start) - pd.Timedelta(hours=1)
        train = pd.DataFrame({"irradiance_wm2": weather.irradiance_wm2, "actual": actual.pv_kw})
        train = train.loc[train.index + STEP <= end].dropna()
        assert len(train) > 30
        model = LinearRegression(positive=True).fit(train[["irradiance_wm2"]], train.actual)
        training_rows.append(dict(target="pv_kw", model=CHOICES["pv_kw"], first_target_day=start,
                                  cutoff=end, latest_train_interval_end=train.index.max()+STEP,
                                  n_train=len(train), available_rows=len(train)))
        return dict(model=model, columns=features["pv_kw"], cutoff=end,
                    train_end=train.index.max()+STEP, n_train=len(train))

    def predict_ventilation(index):
        lags = weekly_lags(signals.ventilation_kw.clip(lower=0), index)
        count = lags.count(axis=1)
        power = lags.median(axis=1).where(count >= 2)
        route = np.where(count < 2,"missing_history",np.where(count < 4,"partial_history","complete_history"))
        return prediction_frame(index, power, 4-count, route)

    def replay(target, start, end):
        index = grid(start,end)
        if target == "ventilation_kw":
            return predict_ventilation(index)
        if target == "pv_kw":
            fit_day = min(start, "2022-07-01")
            if fit_day not in bundles[target]:
                bundles[target][fit_day] = fit_pv(fit_day)
            return predict_pv(bundles[target][fit_day],index, weather)
        starts = [d.date().isoformat() for d in pd.date_range(start,end,freq="MS",inclusive="left")] if target == "office_kw" else [start]
        chunks = []
        for first,last in zip(starts,[*starts[1:],end]):
            if first not in bundles[target]:
                bundles[target][first] = fit_policy(target,first)
            bundle = bundles[target][first]
            block = feature_data[target][0].loc[grid(first,last)]
            assert bundle["train_end"] <= origins(block.index).min()
            chunks.append(predict_policy(bundle,block))
        return pd.concat(chunks)

    def weekly_baseline(target, index):
        # No imputation: compare both references on the same supported observations.
        return weekly_lags(actual[target],index).lag_7d

    def forecast_frame(target, name, role, prediction):
        index = prediction.index
        q = flags[target].reindex(index)
        interval_end = index + STEP
        # Only the tree references are issued at the original 18:00 forecast time.
        issued = target in ("office_kw","lobby_kw")
        issue = origins(index) if issued else pd.DatetimeIndex([pd.NaT]*len(index),dtype=index.dtype)
        available = issue if issued else (index+WEATHER_DELAY if target=="pv_kw" else index)
        decision = index+WEATHER_DELAY if target=="pv_kw" else interval_end
        observed = actual[target].reindex(index)
        age = (feature_data[target][0].loc[index,"hours_since_measurement"] if issued
               else np.full(len(index),np.nan,dtype=np.float32))
        # Match the notebook's issue-time Parquet precision without changing the other clocks.
        f = pd.DataFrame(dict(timestamp=index,issue_time=issue.as_unit("us"),interval_end=interval_end,
                             reference_available_time=available,decision_available_at=decision,
                             target=target,role=role,model=name,variant="baseline" if role!="selected" else "reference",
                             forecast_source=prediction.route.to_numpy(),expected_kw=prediction.pred.to_numpy(),
                             primary_available=prediction.pred.notna().to_numpy() & prediction.route.ne("statistical_fallback").to_numpy(),
                             missing_features=prediction.missing_features.to_numpy(),
                             structural_missing_features=prediction.structural_missing_features.to_numpy(),
                             hours_since_measurement=np.asarray(age),observed_kw=observed.to_numpy(),
                             operational_ok=q.operational_ok.to_numpy(),accounting_ok=q.accounting_ok.to_numpy(),
                             raw_count=q.raw_count.to_numpy(),sparse_raw=q.sparse_raw.to_numpy(),
                             publisher_issue=q.publisher_issue.to_numpy(),raw_corrected_disagreement=q.raw_corrected_disagreement.to_numpy(),
                             daylight=(weather.solar_daylight & weather.pv_weather_ok & weather.irradiance_wm2.ge(30)).reindex(index).fillna(False).to_numpy(),
                             solar_daylight=weather.solar_daylight.reindex(index).fillna(False).to_numpy(),
                             solar_elevation_deg=weather.solar_elevation_deg.reindex(index).to_numpy(),
                             pv_weather_ok=weather.pv_weather_ok.reindex(index).fillna(False).to_numpy(),
                             irradiance_night_conflict=weather.irradiance_night_conflict.reindex(index).fillna(False).to_numpy(),
                             irradiance_flatline=weather.irradiance_flatline.reindex(index).fillna(False).to_numpy(),
                             raw_irradiance_wm2=weather.raw_irradiance_wm2.reindex(index).to_numpy(),
                             temperature_c=weather.temperature_c.reindex(index).to_numpy(),
                             irradiance_wm2=weather.irradiance_wm2.reindex(index).to_numpy(),
                             weather_available_time=index+WEATHER_DELAY,issued_weather_available=False,
                             unit=METERS[target][3],sensor_id=METERS[target][0]))
        f["reference_type"] = {"office_kw":"day_ahead","lobby_kw":"day_ahead","ventilation_kw":"historical_profile","pv_kw":"weather_conditioned"}[target]
        f["split"] = np.select([f.timestamp<CAL_START,f.timestamp<DET_VAL_START,f.timestamp<TEST_START],
                               ["detector_train","detector_calibration","detector_validation"],default="test")
        f["eligible"] = f.operational_ok & f.observed_kw.notna() & f.expected_kw.notna()
        f["accounting_ok"] &= f.observed_kw.notna()
        # Positive means excess consumption or missing generation.
        direction = -1 if target=="pv_kw" else 1
        f["residual_kw"] = (direction*(f.observed_kw-f.expected_kw)).where(f.eligible)
        return f

    # The original fold schedule also supplies detector training/calibration data.
    development_frames, retrospective_frames = [], []
    for target in TARGETS:
        for fold, start, end in FOLDS + [("2023", "2023-01-01", "2024-01-01")]:
            prediction = replay(target, start, end)
            selected = forecast_frame(target, CHOICES[target], "selected", prediction)
            base = weekly_baseline(target, prediction.index)
            baseline = prediction_frame(prediction.index, base, base.isna().astype(int),
                                        np.where(base.notna(), "weekly_history", "missing_history"))
            baseline = forecast_frame(target, "Weekly persistence", "weekly_persistence", baseline)
            baseline["issue_time"] = pd.Series(pd.NaT,index=baseline.index,dtype=baseline.issue_time.dtype)
            baseline["reference_available_time"] = baseline.timestamp
            baseline["decision_available_at"] = baseline.interval_end
            baseline["reference_type"] = "historical_profile"
            if fold == "2023":
                retrospective_frames.extend([selected, baseline])
            else:
                development_frames.extend([selected.assign(fold=fold), baseline.assign(fold=fold)])
    development = pd.concat(development_frames, ignore_index=True)
    retrospective = pd.concat(retrospective_frames, ignore_index=True)
    combined = pd.concat([development.loc[development.timestamp >= DETECTOR_START].drop(columns="fold"),
                          retrospective], ignore_index=True)
    comparison = pd.concat([combined.loc[combined.target.eq(t) & combined.role.eq(role)]
                            for t in TARGETS for role in ("selected", "weekly_persistence")], ignore_index=True)
    selected = comparison.loc[comparison.role.eq("selected")].drop(columns="role").reset_index(drop=True)
    if selected.duplicated(["target", "timestamp"]).any():
        raise ValueError("Duplicate forecasts")
    assert (selected.reference_available_time <= selected.decision_available_at).all()
    assert selected.loc[~selected.eligible, "residual_kw"].isna().all()
    assert selected.loc[selected.split.eq("test")].groupby("target").size().eq(35040).all()
    pv = selected.loc[selected.target.eq("pv_kw")]
    assert pv.loc[~pv.pv_weather_ok, "expected_kw"].isna().all()
    assert pv.loc[pv.pv_weather_ok & ~pv.solar_daylight, "expected_kw"].eq(0).all()
    config = dict(choices=CHOICES, feature_order=features, model_params=PARAMS, updates=UPDATE,
                  folds=FOLDS, seed=SEED, weather_delay_hours=1, pv_weather_screen=PV_WEATHER_SCREEN)
    config["selection_sha256"] = hashlib.sha256(json.dumps(dict(choices=CHOICES, features=features, params=PARAMS,
        updates=UPDATE, pv_weather_screen=PV_WEATHER_SCREEN), sort_keys=True).encode()).hexdigest()
    return dict(selected=selected, comparison=comparison, development=development,
                bundles=bundles, training_coverage=pd.DataFrame(training_rows), configuration=config)


def run_forecasting(project_root, prepared):
    """Pipeline entry: fit references and write application-only artifacts."""
    root = Path(project_root).resolve()
    stage = root / "artifacts/application_runs/forecasting"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "manifest.json").unlink(missing_ok=True)
    upstream = root / "artifacts/application_runs/processing/manifest.json"
    if not upstream.is_file() or json.loads(upstream.read_text(encoding="utf-8")).get("status") != "complete":
        raise ValueError("Run processing successfully before forecasting.")
    result = fit_forecasts(prepared)
    tables = {"selected_forecasts.parquet": result["selected"][forecast_columns],
              "anomaly_input.parquet": result["selected"],
              "comparison_forecasts.parquet": result["comparison"],
              "development_forecasts.parquet": result["development"],
              "training_coverage.csv": result["training_coverage"]}
    manifest = publish_stage(stage, tables, {"forecast_configuration.json": result["configuration"]},
                             {"forecast_models.joblib": result["bundles"]},
                             processing_manifest_sha256=sha256(upstream),
                             selection_sha256=result["configuration"]["selection_sha256"])
    result.update(artifact_dir=stage, manifest=manifest)
    return result

def replay_expected(target, window, changed, truth, phase, prepared, bundles):
    injected = window.copy()
    injected["actual_kw"] = changed
    if target == "pv_kw":
        return injected  # Irradiance does not depend on observed PV output.
    first = truth.index[truth.gt(0)].min()
    if target == "ventilation_kw":
        # These short episodes cannot enter a seven-day lag within the window.
        assert window.index.max() < first + pd.Timedelta(days=6)
        return injected
    affected = window.index[window.issue_time >= first + STEP]
    if len(affected) == 0:
        return injected
    signal = prepared["signals"][target].copy()
    signal.loc[truth.index[truth.gt(0)]] = changed.loc[truth.gt(0)]
    x, _ = make_features(signal, affected)
    if target == "office_kw":
        keys = affected.tz_convert(TZ).strftime("%Y-%m-01")
    else:
        key = "2022-10-01" if phase == "development" else "2023-01-01"
        keys = np.repeat(key, len(affected))
    for key in np.unique(keys):
        ix = affected[keys == key]
        bundle = bundles[target][key]
        assert bundle["train_end"] <= window.loc[ix, "issue_time"].min()
        injected.loc[ix, "expected_kw"] = predict_policy(bundle, x.loc[ix]).pred
    return injected
