"""Selected anomaly detectors from Notebook 03; no model search or plots.

The same flags produce the historical ledger and impact input. Quality rules
limit usable energy, not the choice of detector. DBSCAN uses calibrated distance
from the fitted core points, not a second fit on evaluation observations.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from ..processing.data_preprocessing import TZ, STEP, HOURS, TARGETS, NAMES, sha256
from ..processing.feature_engineering import utc
from . import publish_stage

TRAIN, CAL, VAL, TEST, END = map(utc, ("2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01", "2024-01-01"))
SEED, FIT_CAP = 42, 3000
SELECTED_METHODS = {"office_kw": "Quantile baseline", "ventilation_kw": "Global quantile (matched alert rate)",
                    "lobby_kw": "DBSCAN", "pv_kw": "DBSCAN"}
POLICIES = {"office_kw": (.99, "contextual"), "ventilation_kw": (.99, "global"),
            "lobby_kw": (.99, "contextual"), "pv_kw": (.95, "contextual")}

def residual(frame, target):
    return frame.expected_kw - frame.actual_kw if target == "pv_kw" else frame.actual_kw - frame.expected_kw

def eligible(frame, target, light=30):
    valid = frame.actual_kw.notna() & frame.expected_kw.notna()
    if target == "pv_kw":
        valid &= frame.pv_weather_ok & frame.solar_daylight & frame.irradiance_wm2.ge(light)
    return valid

def valid_pv_low_light(frame, light):
    # Known valid night or low light is a zero-loss interval, not an active test.
    return (frame.pv_weather_ok & frame.actual_kw.notna() & frame.expected_kw.notna()
            & (~frame.solar_daylight | frame.irradiance_wm2.lt(light)))

def contexts(frame, target, scheme):
    if scheme == "global":
        return np.zeros(len(frame), dtype=int)
    if target == "pv_kw":
        return np.where(frame.irradiance_wm2 >= 250, 1, 0)
    return frame.workhours.to_numpy()

def calibrate(frame, target, quantile, scheme, scale, persistence=1):
    light = 30 if target == "pv_kw" else 0
    valid = eligible(frame, target, light)
    deviation = residual(frame, target)
    assert valid.any(), f"No calibration residuals: {target}"
    floor = .02 * scale
    pooled = max(floor, float(deviation[valid].quantile(quantile)))
    context = contexts(frame, target, scheme)
    thresholds, counts = {}, {}
    for value in np.unique(context):
        mask = valid & (context == value)
        counts[str(value)] = int(mask.sum())
        thresholds[str(value)] = max(floor, float(deviation[mask].quantile(quantile))) if mask.sum() >= 30 else pooled
    return dict(target=target, name=f"{scheme.title()} Q{quantile*100:g}", quantile=quantile,
                scheme=scheme, persistence=persistence, light=light, floor_kw=floor,
                thresholds=thresholds, context_counts=counts, global_threshold=pooled,
                calibration_end=VAL.isoformat())

def runs(flags, adjacent):
    previous = np.r_[False, flags[:-1]] & adjacent
    following = np.r_[flags[1:], False] & np.r_[adjacent[1:], False]
    return np.flatnonzero(flags & ~previous), np.flatnonzero(flags & ~following)+1

def detect(frame, card):
    target = card["target"]
    valid = eligible(frame, target, card["light"]).to_numpy()
    direction = residual(frame, target).to_numpy()
    context = contexts(frame, target, card["scheme"])
    threshold = np.array([card["thresholds"].get(str(k), card["global_threshold"]) for k in context])
    adjacent = np.r_[False, frame.index[1:] == frame.index[:-1] + STEP]
    starts, ends = runs(valid & (direction > threshold), adjacent)
    member = np.zeros(len(frame), dtype=bool)
    event_id = np.full(len(frame), -1, dtype=int)
    confirmed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    for i, (start, end) in enumerate(zip(starts, ends)):
        if end-start >= card["persistence"]:
            member[start:end] = True
            event_id[start:end] = i
            confirmed.iloc[start:end] = frame.decision_available_at.iloc[start+card["persistence"]-1]
    accounting = valid & frame.accounting.to_numpy()
    if target == "pv_kw":
        # Valid low-light quarters have zero attributed loss, not an active test.
        accounting |= (frame.accounting & valid_pv_low_light(frame, card["light"])).to_numpy()
    point = np.where(member, np.maximum(direction, 0)*HOURS, 0.)
    boundary = np.where(member, np.maximum(direction-threshold, 0)*HOURS, 0.)
    return pd.DataFrame(dict(valid=valid, accounting_eligible=accounting,
                             residual_kw=direction, threshold_kw=threshold, member=member,
                             event_id=event_id, confirmed_at=confirmed,
                             point_kwh=np.where(valid, point, np.nan),
                             boundary_kwh=np.where(valid, boundary, np.nan),
                             accounting_point_kwh=np.where(accounting, point, np.nan),
                             accounting_boundary_kwh=np.where(accounting, boundary, np.nan)), index=frame.index)

def features(frame, target):
    """Two understandable features, available at the original decision time."""
    return pd.DataFrame({'directional_residual_kw': residual(frame, target),
                         'expected_kw': frame.expected_kw}, index=frame.index)

def valid_mask(frame, target):
    x = features(frame, target)
    return eligible(frame, target) & np.isfinite(x).all(axis=1)

class DBSCANNovelty:
    """Fit DBSCAN once; score new points by distance to the nearest core point.

    sklearn DBSCAN has no predict method. Distance > eps is the native-style
    novelty rule; here the distance score is calibrated like all other models.
    No refitting or clustering of evaluation observations.
    """
    def fit(self, x):
        self.min_samples = 10
        neighbors = NearestNeighbors(n_neighbors=self.min_samples).fit(x)
        distances = neighbors.kneighbors(x)[0][:, -1]
        self.eps = max(float(np.quantile(distances, .95)), 1e-8)
        cluster = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(x)
        if not len(cluster.components_):
            raise ValueError('DBSCAN produced no core samples')
        self.core = NearestNeighbors(n_neighbors=1).fit(cluster.components_)
        self.n_core = len(cluster.components_)
        self.n_noise = int((cluster.labels_ == -1).sum())
        return self

    def anomaly_score(self, x):
        return self.core.kneighbors(x)[0][:, 0] / self.eps

def matched_cutoff(values, n_valid, rate):
    """Choose a strict > cutoff with at most floor(rate * n_valid) alerts.

    Values already satisfy the directional gate. Ties may reduce achieved rate.
    """
    values = np.sort(np.asarray(values, dtype=float))
    if not len(values):
        return None
    budget = int(np.floor(rate * n_valid + 1e-9))
    if budget >= len(values):
        return float(np.nextafter(values[0], -np.inf))
    return float(values[len(values) - budget - 1])


def fit_selected(frame, target, scale):
    """Fit only the fixed winner, keeping the notebook's calibration budget."""
    train = frame.loc[(frame.index >= TRAIN) & (frame.index < CAL)
                      & (frame.decision_available_at <= CAL)]
    cal = frame.loc[(frame.index >= CAL) & (frame.index < VAL)
                    & (frame.decision_available_at <= VAL)]
    original = calibrate(cal, target, *POLICIES[target], scale)
    method = SELECTED_METHODS[target]
    cal_valid = valid_mask(cal, target)
    n_valid = int(cal_valid.sum())
    if not n_valid:
        raise ValueError(f"{target}: no valid calibration rows")
    rate = float((detect(cal, original).member & cal_valid).sum() / n_valid)
    floor = .02 * scale
    cal_x = features(cal, target).loc[cal_valid]
    gate = cal_x.directional_residual_kw.to_numpy() > floor
    fitted = dict(original=original, floor=floor, cutoffs={}, method=method)
    card = dict(target=target, method=method, name=method, light=30 if target == "pv_kw" else 0,
                floor_kw=float(floor))
    if method == "Quantile baseline":
        card.update(original)
        card["method"] = method
    elif method == "Global quantile (matched alert rate)":
        cutoff = matched_cutoff(cal_x.directional_residual_kw.to_numpy()[gate], n_valid, rate)
        fitted["cutoffs"][method] = cutoff
        card["cutoff"] = cutoff
    else:
        train_x = features(train, target).loc[valid_mask(train, target)]
        if len(train_x) < 30:
            raise ValueError(f"{target}: fewer than 30 valid training rows")
        sample = train_x.sample(n=min(FIT_CAP, len(train_x)), random_state=SEED).sort_index()
        scaler = RobustScaler().fit(sample)
        model = DBSCANNovelty().fit(scaler.transform(sample))
        score = model.anomaly_score(scaler.transform(cal_x))
        cutoff = matched_cutoff(score[gate], n_valid, rate)
        # Save only standard sklearn objects, not a custom class instance.
        fitted.update(scaler=scaler, core_neighbors=model.core, eps=model.eps,
                      n_core=model.n_core, n_noise=model.n_noise)
        fitted["cutoffs"][method] = cutoff
        card["score_cutoff"] = cutoff
    fitted["card"] = card
    return fitted

def predict_one(frame, target, fitted, method):
    """Use one rule for an asset in both evaluation and historical replay."""
    valid = valid_mask(frame, target)
    if method == "Quantile baseline":
        return detect(frame, fitted["original"]).member & valid
    flags = pd.Series(False, index=frame.index)
    x = features(frame, target).loc[valid]
    cutoff = fitted["cutoffs"][method]
    if len(x) and cutoff is not None:
        direction = x.directional_residual_kw.to_numpy()
        if method == "Global quantile (matched alert rate)":
            score = direction
        else:
            score = fitted["core_neighbors"].kneighbors(fitted["scaler"].transform(x))[0][:, 0] / fitted["eps"]
        flags.loc[valid] = (direction > fitted["floor"]) & (score > cutoff)
    return flags

def detect_selected(frame, fitted):
    card = fitted["card"]
    target, method = card["target"], card["method"]
    valid = valid_mask(frame, target)
    direction = residual(frame, target)
    # Use exactly the same decision rule as the model comparison.
    flag = predict_one(frame, target, fitted, method)
    if method == "Quantile baseline":
        context = contexts(frame, target, card["scheme"])
        cutoff = pd.Series([card["thresholds"].get(str(k), card["global_threshold"])
                            for k in context], index=frame.index)
    else:
        score_cutoff = fitted["cutoffs"][method]
        # For ML this is only the minimum residual gate, not a power decision boundary.
        minimum = fitted["floor"]
        if method == "Global quantile (matched alert rate)" and score_cutoff is not None:
            minimum = max(minimum, score_cutoff)
        cutoff = pd.Series(minimum, index=frame.index)

    adjacent = np.r_[False, frame.index[1:] == frame.index[:-1] + STEP]
    starts, ends = runs(flag.to_numpy(), adjacent)
    event_id = np.full(len(frame), -1, dtype=int)
    confirmed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    for i, (start, end) in enumerate(zip(starts, ends)):
        event_id[start:end] = i
        confirmed.iloc[start:end] = frame.decision_available_at.iloc[start]

    accounting = valid & frame.accounting
    if target == "pv_kw":
        accounting |= frame.accounting & valid_pv_low_light(frame, card["light"])
    point = direction.clip(lower=0).where(flag, 0.) * HOURS
    # Same alerts, smaller energy estimate: above the residual cutoff or minimum gate.
    sensitivity = (direction - cutoff).clip(lower=0).where(flag, 0.) * HOURS
    return pd.DataFrame(dict(valid=valid, accounting_eligible=accounting,
        residual_kw=direction, threshold_kw=cutoff, member=flag, event_id=event_id,
        confirmed_at=confirmed, point_kwh=point.where(valid), boundary_kwh=sensitivity.where(valid),
        accounting_point_kwh=point.where(accounting), accounting_boundary_kwh=sensitivity.where(accounting)),
        index=frame.index)

def make_ledger(frame, fitted):
    card = fitted["card"]
    target = card["target"]
    result = detect_selected(frame, fitted)
    f = frame.drop(columns=["residual_kw"], errors="ignore").join(result)
    f["target"] = target
    f["detector"] = card["name"]
    f["detector_active"] = f.valid
    f["scored"] = f.valid
    if target == "pv_kw":
        f["scored"] |= valid_pv_low_light(f, card["light"])
    f["alert"] = f.member
    f["event_id"] = np.where(f.member, target+"-"+f.event_id.astype(str), None)
    f["detection_reference_kw"] = f.expected_kw
    f["boundary_kw"] = f.expected_kw + (-1 if target == "pv_kw" else 1)*f.threshold_kw
    f["directional_excess_kw"] = f.residual_kw.clip(lower=0)
    f["abnormal_energy_kwh"] = f.point_kwh.fillna(0).where(f.scored)
    f["conservative_energy_kwh"] = f.boundary_kwh.fillna(0).where(f.scored)
    f["accounting_abnormal_energy_kwh"] = f.accounting_point_kwh
    f["accounting_conservative_energy_kwh"] = f.accounting_boundary_kwh
    f["pv_preliminary_exposure"] = (target == "pv_kw") & f.alert
    # The reference already conditions on observed weather. This is not a second fault test.
    f["weather_assessment"] = "not applicable"
    if target == "pv_kw":
        f["weather_assessment"] = np.select(
            [f.irradiance_night_conflict, f.irradiance_flatline, ~f.pv_weather_ok, f.alert],
            ["nighttime irradiance inconsistency", "suspicious positive irradiance flatline",
             "invalid or missing weather", "potential weather-adjusted shortfall"],
            default="valid weather; no flagged shortfall")
    return f


def prepare_detection_frames(prepared, selected):
    """Check and adapt the forecasting ledger to detector inputs."""
    raw, quality, data = prepared["raw_panel"], prepared["quality"], selected
    pv_weather_fields = ["solar_daylight", "solar_elevation_deg", "pv_weather_ok",
                         "irradiance_night_conflict", "irradiance_flatline"]
    if data.duplicated(["target", "timestamp"]).any():
        raise ValueError("Duplicate forecast rows")
    frames, signals, scales = {}, {}, {}
    for target in TARGETS:
        q = quality.loc[quality.target.eq(target)].set_index("timestamp").reindex(raw.index)
        signals[target] = raw[target].where(q.operational_ok)
        actual = signals[target].where(~q.material_negative).clip(lower=0).replace([np.inf, -np.inf], np.nan)
        if target == "pv_kw":
            actual = actual.where(actual.index >= utc("2021-02-11"))
        scales[target] = max(.5, float(actual.loc[actual.index < CAL].quantile(.85)))
        f = data.loc[data.target.eq(target)].set_index("timestamp").sort_index()
        assert f.index.equals(pd.date_range(TRAIN, END, freq=STEP, inclusive="left", name="timestamp"))
        np.testing.assert_allclose(f.observed_kw, actual.reindex(f.index), equal_nan=True)
        for column in ("operational_ok", "accounting_ok", "sparse_raw", "raw_count"):
            expected = q[column].reindex(f.index)
            if column == "accounting_ok":
                expected = expected & f.observed_kw.notna()
            np.testing.assert_array_equal(f[column], expected)
        assert (f.interval_end == f.index + STEP).all()
        assert (f.reference_available_time <= f.decision_available_at).all()
        assert (f.decision_available_at >= f.interval_end).all()
        if target == "pv_kw":
            assert (f.decision_available_at == f.interval_end + pd.Timedelta(hours=1)).all()
            for column in pv_weather_fields:
                np.testing.assert_array_equal(f[column], raw[column].reindex(f.index))
            np.testing.assert_allclose(f.raw_irradiance_wm2, raw.irradiance_wm2.reindex(f.index), equal_nan=True)
            np.testing.assert_allclose(f.irradiance_wm2, raw.pv_irradiance_wm2.reindex(f.index), equal_nan=True)
            assert f.loc[~f.pv_weather_ok, "expected_kw"].isna().all()
            assert f.loc[f.pv_weather_ok & ~f.solar_daylight, "expected_kw"].eq(0).all()
        else:
            assert (f.decision_available_at == f.interval_end).all()
        if target in ("office_kw", "lobby_kw"):
            assert (f.issue_time < f.index).all()
        else:
            assert f.issue_time.isna().all()
        f["actual_kw"] = f.observed_kw
        f["hours"] = HOURS
        local = f.index.tz_convert(TZ)
        f["workhours"] = ((local.dayofweek < 5) & (local.hour >= 7) & (local.hour < 19)).astype(int)
        f["month"] = local.strftime("%Y-%m")
        f["accounting"] = f.accounting_ok & f.actual_kw.notna()
        f["low_conf"] = f.forecast_source.str.contains("fallback|partial", na=False)
        frames[target] = f

    return frames, scales

impact_columns = ["timestamp","interval_end","issue_time","reference_available_time","decision_available_at","confirmed_at",
    "target","sensor_id","unit","observed_kw","expected_kw","detection_reference_kw","boundary_kw","residual_kw","threshold_kw",
    "operational_ok","accounting_ok","accounting_eligible","scored","detector_active","daylight","alert","event_id",
    "directional_excess_kw","abnormal_energy_kwh","accounting_abnormal_energy_kwh","conservative_energy_kwh","accounting_conservative_energy_kwh",
    "forecast_source","detector","sparse_raw","publisher_issue","low_conf",
    "pv_preliminary_exposure","weather_assessment","solar_daylight","solar_elevation_deg","pv_weather_ok","irradiance_night_conflict","irradiance_flatline","raw_irradiance_wm2","irradiance_wm2"]


def fit_anomalies(prepared, forecast_result):
    """Calibrate the four selected detectors and create one 2023 event ledger."""
    frames, scales = prepare_detection_frames(prepared, forecast_result["selected"])
    states = {}
    with threadpool_limits(limits=2):
        for target, frame in frames.items():
            states[target] = fit_selected(frame, target, scales[target])
    selected_cards = {t: state["card"] for t, state in states.items()}
    ledgers = {t:make_ledger(f.loc[TEST:END-STEP], states[t]) for t,f in frames.items()}
    alerts = pd.concat([f.reset_index() for f in ledgers.values()], ignore_index=True)
    summary = alerts.groupby("target").agg(quarters=("timestamp","size"), monitored=("detector_active","sum"),
        flagged=("alert","sum"), events=("event_id","nunique"), accounting_quarters=("accounting_eligible","sum"),
        point_kwh=("abnormal_energy_kwh",lambda s:s.sum(min_count=1)), boundary_kwh=("conservative_energy_kwh",lambda s:s.sum(min_count=1)),
        accounting_point_kwh=("accounting_abnormal_energy_kwh",lambda s:s.sum(min_count=1)),
        accounting_boundary_kwh=("accounting_conservative_energy_kwh",lambda s:s.sum(min_count=1)))
    summary["alert_pct"] = 100*summary.flagged/summary.monitored
    summary["monitoring_pct"] = 100*summary.monitored/summary.quarters
    summary["accounting_pct"] = 100*summary.accounting_quarters/summary.quarters
    monthly = alerts.groupby(["target","month"]).agg(monitored=("detector_active","sum"), flagged=("alert","sum"))
    monthly["alert_pct"] = 100*monthly.flagged/monthly.monitored
    monthly = monthly.reset_index()

    # Review the event catalogue and why alerts fired.
    events = (alerts.loc[alerts.alert].groupby(["target","event_id"],as_index=False)
              .agg(start=("timestamp","min"), end=("interval_end","max"), detected_at=("confirmed_at","min"),
                   quarters=("timestamp","size"), peak_excess_kw=("directional_excess_kw","max"),
                   point_kwh=("abnormal_energy_kwh","sum"), boundary_kwh=("conservative_energy_kwh","sum"),
                   accounting_point_kwh=("accounting_abnormal_energy_kwh",lambda s:s.sum(min_count=1)),
                   accounting_boundary_kwh=("accounting_conservative_energy_kwh",lambda s:s.sum(min_count=1)),
                   low_confidence_quarters=("low_conf","sum"), publisher_issue_quarters=("publisher_issue","sum"),
                   unit=("unit","first"), detector=("detector","first")))
    events["duration_hours"] = events.quarters*HOURS
    events["estimated_start"] = events.start
    events["energy_unit"] = "kWh electrical"
    events["review_reason"] = np.select([events.target.eq("pv_kw"), events.target.eq("ventilation_kw")],
                                        ["Potential weather-adjusted generation shortfall", "Operating-profile deviation"],
                                        default="Positive energy deviation")

    impact = alerts[impact_columns].copy()
    assert alerts.groupby("target").size().eq(35040).all()
    assert not alerts.duplicated(["target", "timestamp"]).any()
    assert not (alerts.alert & ~alerts.detector_active).any()
    assert alerts.loc[~alerts.scored, "abnormal_energy_kwh"].isna().all()
    assert alerts.loc[~alerts.accounting_eligible, "accounting_abnormal_energy_kwh"].isna().all()
    assert (alerts.loc[alerts.accounting_eligible, "accounting_conservative_energy_kwh"] <=
            alerts.loc[alerts.accounting_eligible, "accounting_abnormal_energy_kwh"] + 1e-10).all()
    assert np.isclose(events.point_kwh.sum(), alerts.abnormal_energy_kwh.sum())
    assert np.allclose(events.duration_hours, (events.end-events.start).dt.total_seconds()/3600)
    assert impact[["timestamp", "target", "alert", "detector"]].equals(alerts[["timestamp", "target", "alert", "detector"]])
    pv = alerts.loc[alerts.target.eq("pv_kw")]
    assert not (pv.alert & (~pv.pv_weather_ok | ~pv.solar_daylight)).any()
    config = dict(choices={t:c["name"] for t,c in selected_cards.items()}, detector_specs=selected_cards,
                  forecast_choices=forecast_result["configuration"]["choices"], impact_assets=TARGETS,
                  pv_weather_screen=forecast_result["configuration"]["pv_weather_screen"],
                  calibration_start=CAL.isoformat(), calibration_end=VAL.isoformat(), validation_end=TEST.isoformat(),
                  synthetic_seeds=[11,29], evaluation_seeds=[43,71],
                  energy_estimator="Positive directional residual times 0.25 h; sensitivity subtracts the quantile cutoff or minimum ML residual gate")
    config["selection_sha256"] = hashlib.sha256(json.dumps(dict(cards=selected_cards, impact_assets=TARGETS), sort_keys=True).encode()).hexdigest()
    return dict(alerts=alerts, impact=impact, events=events, summary=summary.reset_index(), monthly=monthly,
                frames=frames, scales=scales, states=states, configuration=config)


def run_anomaly_detection(project_root, prepared, forecast_result):
    """Pipeline entry: generate selected detector outputs under application_runs."""
    root = Path(project_root).resolve()
    stage = root / "artifacts/application_runs/anomaly_detection"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "manifest.json").unlink(missing_ok=True)
    upstream = root / "artifacts/application_runs/forecasting/manifest.json"
    processing = root / "artifacts/application_runs/processing/manifest.json"
    if not upstream.is_file() or not processing.is_file():
        raise ValueError("Run processing and forecasting first.")
    prior = json.loads(upstream.read_text(encoding="utf-8"))
    if prior.get("status") != "complete" or prior.get("processing_manifest_sha256") != sha256(processing):
        raise ValueError("Forecasting artifacts do not belong to current processing run.")
    result = fit_anomalies(prepared, forecast_result)
    manifest = publish_stage(stage, {"anomaly_results.parquet": result["alerts"],
        "impact_input.parquet": result["impact"], "anomaly_events.parquet": result["events"],
        "historical_summary.csv": result["summary"], "monthly_alerts.csv": result["monthly"]},
        {"anomaly_configuration.json": result["configuration"]}, {"anomaly_models.joblib": result["states"]},
        processing_manifest_sha256=sha256(processing), forecast_manifest_sha256=sha256(upstream),
        forecast_selection_sha256=forecast_result["configuration"]["selection_sha256"],
        selection_sha256=result["configuration"]["selection_sha256"])
    result.update(artifact_dir=stage, manifest=manifest)
    return result
