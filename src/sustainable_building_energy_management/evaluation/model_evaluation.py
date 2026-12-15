"""Evaluate the fixed references and detectors from notebooks 02, 03 and 05.

No model selection, fitting, plots or notebook execution. Synthetic labels are
used only to score the already fitted detectors. The statistical baseline is
retained for comparison; other research candidates are not rerun.
"""
from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from ..processing.data_preprocessing import TZ, STEP, HOURS, TARGETS, NAMES, EVALUATION
from ..training.forecasting import replay_expected
from ..training.anomaly_detection import (VAL, TEST, END, eligible, valid_mask,
                                           predict_one, detect_selected)

R2_MIN_STD_KW = .01
BASELINE = "Quantile baseline"

def scores(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    valid = np.isfinite(y) & np.isfinite(pred)
    actual_y, expected_y = y[valid], pred[valid]
    error = expected_y - actual_y
    sst = np.square(actual_y - actual_y.mean()).sum() if len(actual_y) else 0
    return dict(n=int(valid.sum()), calendar_n=len(y),
                coverage=float(valid.mean()) if len(y) else np.nan,
                observation_coverage=float(np.isfinite(y).mean()) if len(y) else np.nan,
                r2=1-np.square(error).sum()/sst if len(actual_y) >= 2 and np.std(actual_y) >= R2_MIN_STD_KW else np.nan,
                mse=np.square(error).mean() if len(error) else np.nan,
                mae=np.abs(error).mean() if len(error) else np.nan,
                rmse=np.sqrt(np.square(error).mean()) if len(error) else np.nan,
                bias=error.mean() if len(error) else np.nan)


def daily_scores(y, pred):
    frame = pd.DataFrame({"actual": y, "expected": pred})
    frame["valid"] = frame.actual.notna() & frame.expected.notna()
    local_day = frame.index.tz_convert(TZ).normalize()
    daily = frame.groupby(local_day).agg(complete=("valid", "all"), n=("valid", "size"),
                                        actual=("actual", "sum"), expected=("expected", "sum"))
    quarters = ((daily.index + pd.DateOffset(days=1)) - daily.index).total_seconds() / 900
    daily = daily.loc[daily.complete & daily.n.eq(quarters)]
    error = .25 * (daily.expected - daily.actual)
    return dict(complete_days=len(daily), daily_mae_kwh=error.abs().mean(), daily_bias_kwh=error.mean())


SHAPES = {"office_kw": ("excess", "after_hours", "ramp", "spike"),
          "lobby_kw": ("excess", "after_hours", "ramp", "spike"),
          "ventilation_kw": ("early", "late", "overnight", "active_excess"),
          "pv_kw": ("cloudy_loss", "derating", "outage")}
def scenario_mask(frame, target, shape, scale):
    local = frame.index.tz_convert(TZ)
    if target == "pv_kw":
        mask = eligible(frame, target) & frame.irradiance_wm2.ge(60) & frame.actual_kw.gt(1)
        if shape == "cloudy_loss":
            mask &= frame.irradiance_wm2.lt(350)
    elif shape in ("after_hours", "overnight"):
        mask = frame.workhours.eq(0)
        if shape == "overnight":
            mask &= (local.hour >= 20) | (local.hour < 6)
    elif shape in ("early", "late"):
        # Start-time restriction only: extended operation can run beyond the start hour.
        mask = (local.dayofweek < 5) & (local.hour == (6 if shape == "early" else 18))
    elif shape == "active_excess":
        mask = frame.actual_kw.ge(scale * .25)
    else:
        mask = np.ones(len(frame), dtype=bool)
    return np.asarray(mask, dtype=bool)


def scenarios(target):
    result = []
    for shape in SHAPES[target]:
        durations = [.5, 1, 2] if target == "pv_kw" else ([.25, .5, 1] if shape == "spike" else [.5, 1, 2, 4])
        result.extend(product([shape], durations, ["moderate", "severe"]))
    return result


def balanced_bank(frame, target, phase, seeds, scale, repeats=2):
    supported = (frame.actual_kw.notna() & frame.expected_kw.notna()).to_numpy()
    pad = 8
    prefix = np.r_[0, np.cumsum(supported)]
    inventory, bank = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        used = set()
        for shape, duration, severity in scenarios(target):
            n = round(duration / HOURS)
            desired = scenario_mask(frame, target, shape, scale)
            possible = np.flatnonzero(desired & supported)
            possible = possible[(possible >= pad) & (possible + n + pad <= len(frame))]
            possible = possible[prefix[possible+n+pad] - prefix[possible-pad] == n+2*pad]
            if target == "pv_kw" or shape in ("after_hours", "overnight", "active_excess"):
                dp = np.r_[0, np.cumsum(desired)]
                possible = possible[dp[possible+n] - dp[possible] == n]
            for rep in range(repeats):
                meta = dict(episode=f"{target}:{phase}:balanced:{seed}:{shape}:{duration}:{severity}:{rep}",
                            target=target, phase=phase, seed=seed, repetition=rep, scenario=shape, severity=severity, duration_h=duration)
                start = None
                for i in rng.permutation(possible):
                    i = int(i)
                    if any(i+n+pad > j-pad and j+m+pad > i-pad for j,m in used):
                        continue
                    start = i
                    break
                if start is None:
                    inventory.append(dict(**meta, status="unsupported window"))
                    continue
                used.add((start,n))
                w = frame.iloc[start-pad:start+n+pad].copy()
                hit = w.index[pad:pad+n]
                changed = w.actual_kw.copy()
                amount = .22 if severity == "moderate" else .50
                if target == "pv_kw":
                    if shape == "outage":
                        amount = .90 if severity == "moderate" else 1.
                    changed.loc[hit] *= 1-amount
                else:
                    if shape in ("overnight", "early", "late", "after_hours"):
                        amount = .40 if severity == "moderate" else .75
                    bump = scale*amount
                    if shape == "ramp":
                        bump = bump*np.linspace(.35, 1.65, len(hit))
                    changed.loc[hit] += bump
                truth = (changed-w.actual_kw).abs().fillna(0)*HOURS
                meta.update(start=hit[0], end=hit[-1]+STEP)
                inventory.append(dict(**meta, status="accepted"))
                bank.append((meta,w,changed,truth))
    return bank, inventory

COUNTS = ["TN", "FP", "FN", "TP"]
SCORES = ["accuracy", "precision", "recall", "f1"]
PERIODS = {"development": (VAL, TEST, (11,29)), "retrospective": (TEST, END, (43,71))}


def classification_summary(episodes, keys):
    result = episodes.groupby(keys, as_index=False, sort=False)[COUNTS].sum()
    tn, fp, fn, tp = (result[col].to_numpy() for col in COUNTS)
    def divide(a, b):
        return np.divide(a, b, out=np.zeros(len(a), dtype=float), where=b!=0)
    result["accuracy"] = divide(tn+tp, tn+fp+fn+tp)
    result["precision"] = divide(tp, tp+fp)
    result["recall"] = divide(tp, tp+fn)
    result["f1"] = divide(2*tp, 2*tp+fp+fn)
    return result




def ratio(a, b):
    return a/b if b else np.nan


def evaluate_bank(bank, state):
    rows = []
    for meta, control, injected, truth, valid in bank:
        a, b = detect_selected(injected, state), detect_selected(control, state)
        label = truth.gt(0) & valid
        flag = a.member & valid
        ids = a.loc[flag, "event_id"].unique()
        overlapping = a.loc[flag & label, "event_id"].unique()
        matched = len(overlapping) > 0
        delay = (a.loc[flag & label, "confirmed_at"].min()-truth.index[truth.gt(0)].min()).total_seconds()/60 if matched else np.nan
        accounting = valid & a.accounting_eligible & b.accounting_eligible
        # Ineligible energy is not credited; all injected kWh remain in the denominator.
        point = a.accounting_point_kwh.where(accounting, 0).fillna(0)
        base = b.accounting_point_kwh.where(accounting, 0).fillna(0)
        change = point-base
        rows.append(dict(**meta, event_tp=int(matched), event_fp=len(ids)-int(matched), event_fn=int(not matched),
                         point_tp=int((flag & label).sum()), point_fp=int((flag & ~label).sum()),
                         point_fn=int((~flag & label).sum()), delay_minutes=max(0,delay) if matched else np.nan,
                         truth_kwh=truth.sum(), standalone_kwh=point.sum(), paired_kwh=change.sum(),
                         recognized_kwh=np.minimum(truth, change.clip(lower=0)).sum(), control_kwh=base.sum(),
                         eligible_fraction=valid.mean(), truth_accounting_fraction=ratio(truth[accounting].sum(),truth.sum())))
    if not rows:
        raise ValueError(f"No supported benchmark windows: {state['card']['target']}")
    return pd.DataFrame(rows)


def summarize(episodes):
    truth = episodes.truth_kwh.sum()
    result = dict(episodes=len(episodes), injected_kwh=truth,
                  recovery_pct=100*ratio(episodes.recognized_kwh.sum(), truth),
                  control_ratio=ratio(episodes.control_kwh.sum(),truth),
                  point_false_energy_kwh=episodes.control_kwh.sum(),
                  median_delay_min=episodes.delay_minutes.median(),
                  eligible_fraction=episodes.eligible_fraction.mean())
    for method in ("standalone", "paired"):
        error = episodes[method+"_kwh"]-episodes.truth_kwh
        result[f"point_{method}_wape_pct"] = 100*ratio(error.abs().sum(), truth)
        result[f"point_{method}_bias_kwh"] = error.mean()
    for kind in ("event", "point"):
        tp, fp, fn = (episodes[f"{kind}_{m}"].sum() for m in ("tp", "fp", "fn"))
        result[f"{kind}_precision"] = ratio(tp,tp+fp)
        result[f"{kind}_recall"] = ratio(tp,tp+fn)
        result[f"{kind}_f1"] = ratio(2*tp,2*tp+fp+fn)
    return result

def evaluate_forecasts(forecast_result):
    """Use exactly the notebook's common and full cohorts and daily DST counts."""
    replay = forecast_result['comparison'].query("split == 'test'").copy()
    if replay.duplicated(['timestamp', 'target', 'role']).any():
        raise ValueError('Duplicate forecast intervals')
    metrics, scorecard, development, monthly, regimes = [], [], [], [], []
    for target in TARGETS:
        f = replay.loc[replay.target.eq(target)]
        selected = f.loc[f.role.eq('selected')].set_index('timestamp').sort_index()
        baseline = f.loc[f.role.eq('weekly_persistence')].set_index('timestamp').sort_index()
        if not selected.index.equals(EVALUATION) or not baseline.index.equals(EVALUATION):
            raise ValueError(f'Incomplete 2023 reference grid: {target}')
        np.testing.assert_allclose(selected.observed_kw, baseline.observed_kw, equal_nan=True)
        y, p, b = selected.observed_kw, selected.expected_kw, baseline.expected_kw
        common = y.notna() & p.notna() & b.notna()
        full = scores(y, p)
        match = scores(y.where(common), p)
        base = scores(y.where(common), b)
        name = forecast_result['configuration']['choices'][target]
        for role, model, cohort, actual, pred in [
            ('selected', name, 'full', y, p),
            ('selected', name, 'common', y.where(common), p.where(common)),
            ('weekly_persistence', 'Weekly persistence', 'common', y.where(common), b.where(common))]:
            metrics.append(dict(target=target, role=role, model=model, cohort=cohort,
                                **scores(actual, pred), **daily_scores(actual, pred)))
        scorecard.append(dict(target=target, reference=name,
            reference_type=selected.reference_type.unique().item(), coverage=full['coverage'],
            mae_kw=full['mae'], rmse_kw=full['rmse'], r2=full['r2'], matched_n=match['n'],
            matched_mae_kw=match['mae'], baseline_mae_kw=base['mae'],
            mae_improvement_pct=100*(1-match['mae']/base['mae']) if base['mae']>0 else np.nan))
        for month, g in selected.groupby(selected.index.tz_convert(TZ).month):
            monthly.append(dict(target=target, month=month, **scores(g.observed_kw,g.expected_kw)))
        if target == 'pv_kw':
            selected['regime'] = np.select([~selected.pv_weather_ok, selected.daylight, ~selected.solar_daylight],
                ['invalid or missing irradiance','valid daylight','valid night'], default='valid low light')
            for regime, g in selected.groupby('regime'):
                regimes.append(dict(target=target,regime=regime,**scores(g.observed_kw,g.expected_kw)))
        d = forecast_result['development'].loc[lambda x: x.target.eq(target)]
        for fold, g in d.groupby('fold', sort=False):
            s = g.loc[g.role.eq('selected')].set_index('timestamp').sort_index()
            w = g.loc[g.role.eq('weekly_persistence')].set_index('timestamp').sort_index()
            assert s.index.equals(w.index)
            np.testing.assert_allclose(s.observed_kw, w.observed_kw, equal_nan=True)
            y, p, b = s.observed_kw, s.expected_kw, w.expected_kw
            common = y.notna() & p.notna() & b.notna()
            for role, model, values in [('selected',name,p),('weekly_persistence','Weekly persistence',b)]:
                development.append(dict(target=target,model=model,role=role,fold=fold,
                    own_coverage=(y.notna() & values.notna()).mean(), **scores(y.where(common),values),
                    **daily_scores(y.where(common), values.where(common))))
    return dict(forecast_metrics=pd.DataFrame(metrics), forecast_evaluation=pd.DataFrame(scorecard),
                development_forecast_metrics=pd.DataFrame(development), monthly_forecast_metrics=pd.DataFrame(monthly),
                regime_metrics=pd.DataFrame(regimes))


def evaluate_anomalies(prepared, forecast_result, anomaly_result, *, benchmark_trace=False):
    """Recreate the balanced notebook benchmark with the already fitted states.

    Compare selected versus original quantile on identical eligible quarters.
    Count TN directly (inactive PV and unavailable observations are not normal
    predictions). Energy diagnostics use the selected model only.
    """
    rows, selected_rows, inventory, energy_rows, energy_episodes = [], [], [], [], []
    trace = []
    alerts = anomaly_result['impact']
    with threadpool_limits(limits=2):
        for target in TARGETS:
            frame = anomaly_result['frames'][target]
            state = anomaly_result['states'][target]
            method = state['method']
            name = state['card']['name']
            if name != anomaly_result['configuration']['choices'][target]:
                raise ValueError(f'Detector configuration mismatch: {target}')
            historical = alerts.loc[alerts.target.eq(target)].set_index('timestamp').sort_index()
            assert historical.index.equals(EVALUATION)
            assert historical.detector.eq(name).all()
            ref = forecast_result['selected'].loc[lambda x:x.target.eq(target)&x.split.eq('test')].set_index('timestamp').sort_index()
            np.testing.assert_allclose(historical.observed_kw, ref.observed_kw, equal_nan=True)
            np.testing.assert_allclose(historical.expected_kw, ref.expected_kw, equal_nan=True)
            np.testing.assert_array_equal(historical.alert, predict_one(frame.loc[TEST:END-STEP],target,state,method))
            for phase, (start,end,seeds) in PERIODS.items():
                subset = frame.loc[start:end-STEP].copy()
                subset.loc[subset.decision_available_at > end, 'expected_kw'] = np.nan
                bank, cases = balanced_bank(subset,target,phase,seeds,anomaly_result['scales'][target])
                inventory.extend(cases)
                if not bank:
                    raise ValueError(f'No supported synthetic windows: {target}/{phase}')
                benchmark = []
                for meta, control, changed, truth in bank:
                    injected = replay_expected(target,control,changed,truth,phase,prepared,forecast_result['bundles'])
                    valid = (valid_mask(control,target) & valid_mask(injected,target)
                             & (control.decision_available_at <= end) & (injected.decision_available_at <= end))
                    assert valid.any()
                    benchmark.append((meta,control,injected,truth,valid))
                    for candidate in dict.fromkeys([BASELINE,method]):
                        flags = predict_one(injected,target,state,candidate)
                        tn,fp,fn,tp = confusion_matrix(truth.gt(0).loc[valid], flags.loc[valid], labels=[0,1]).ravel()
                        assert tn+fp+fn+tp == valid.sum()
                        row = dict(**meta,asset=NAMES[target],method=candidate,TN=tn,FP=fp,FN=fn,TP=tp)
                        rows.append(row)
                        if candidate == method:
                            selected_rows.append(dict(**row,detector=name))
                        if benchmark_trace:
                            trace.append(pd.DataFrame(dict(
                                target=target, phase=phase, episode=meta['episode'],
                                scenario=meta['scenario'], duration_h=meta['duration_h'],
                                severity=meta['severity'], seed=meta['seed'], timestamp=truth.index,
                                method=candidate, detector=name if candidate == method else state['original']['name'],
                                eligible=valid.to_numpy(), ground_truth=truth.gt(0).to_numpy(),
                                predicted_anomaly=flags.to_numpy(),
                                injected_delta_kw=(changed-control.actual_kw).to_numpy(),
                            )))
                episodes = evaluate_bank(benchmark,state)
                energy_episodes.append(episodes.assign(method=name))
                h = detect_selected(subset,state)
                energy_rows.append(dict(target=target,phase=phase,method=name,detector=name,
                    alert_rate=ratio(h.member.sum(), h.valid.sum()),accounting_coverage=h.accounting_eligible.mean(),
                    **summarize(episodes)))
    episodes = pd.DataFrame(rows)
    selected_episodes = pd.DataFrame(selected_rows)
    metrics = classification_summary(episodes,['asset','phase','method'])
    cohort = metrics.assign(positive=lambda f:f.TP+f.FN,negative=lambda f:f.TN+f.FP)
    assert cohort.groupby(['asset','phase'])[['positive','negative']].nunique().eq(1).all().all()
    selected = classification_summary(selected_episodes,['target','asset','phase','method','detector'])
    overall = classification_summary(selected_episodes,['phase'])
    # The selected-only comparison is not a new development model search.
    energy = pd.DataFrame(energy_rows)
    dev = energy.query("phase == 'development'").assign(selected=True)
    test = energy.query("phase == 'retrospective'").assign(benchmark="balanced")
    results = []
    for t in TARGETS:
        c = selected.loc[selected.target.eq(t)&selected.phase.eq('retrospective')].iloc[0]
        b = metrics.loc[metrics.asset.eq(NAMES[t])&metrics.phase.eq('retrospective')&metrics.method.eq(BASELINE)].iloc[0]
        e = test.loc[test.target.eq(t)].iloc[0]
        d = dev.loc[dev.target.eq(t)].iloc[0]
        f = alerts.loc[alerts.target.eq(t)]
        results.append(dict(target=t,detector=c.detector,**{k:c[k] for k in COUNTS+SCORES},baseline_f1=b.f1,
            event_f1=e.event_f1,energy_wape_pct=e.point_standalone_wape_pct,development_wape_pct=d.point_standalone_wape_pct,
            recovery_pct=e.recovery_pct,monitored=int(f.detector_active.sum()),flagged=int(f.alert.sum()),events=f.event_id.nunique(),
            monitoring_coverage=f.detector_active.mean(),accounting_coverage=f.accounting_eligible.mean(),
            alert_rate=ratio(f.alert.sum(), f.detector_active.sum())))
    outputs = dict(classification_metrics=metrics,classification_selected=selected.query("phase == 'retrospective'").assign(method=lambda f:f.detector),
                classification_development=selected.query("phase == 'development'").assign(method=lambda f:f.detector),classification_overall=overall,
                classification_scenarios=classification_summary(selected_episodes,['target','phase','scenario','severity']),
                classification_episodes=episodes,scenario_inventory=pd.DataFrame(inventory),
                development_metrics=dev,test_metrics=test,energy_episodes=pd.concat(energy_episodes,ignore_index=True),
                anomaly_evaluation=pd.DataFrame(results))
    if benchmark_trace:
        outputs['benchmark_interval_trace'] = pd.concat(trace,ignore_index=True)
    return outputs


def evaluate_models(prepared, trained, *, benchmark_trace=False):
    """In-memory evaluation, with no writes, fitting or alternate model search."""
    f = evaluate_forecasts(trained['forecasting'])
    a = evaluate_anomalies(prepared,trained['forecasting'],trained['anomaly_detection'],
                           benchmark_trace=benchmark_trace)
    quality = prepared['quality'].loc[lambda x:x.timestamp.isin(EVALUATION)]
    assert not quality.duplicated(['timestamp','target']).any()
    assert quality.groupby('target',observed=True).size().reindex(TARGETS).eq(len(EVALUATION)).all()
    coverage = pd.DataFrame(dict(measurement=quality.groupby('target',observed=True).operational_ok.mean(),
        reference=f['forecast_evaluation'].set_index('target').coverage,
        monitoring=a['anomaly_evaluation'].set_index('target').monitoring_coverage,
        accounting=a['anomaly_evaluation'].set_index('target').accounting_coverage)).reindex(TARGETS)
    return {**f, **a, 'pipeline_coverage':coverage.rename_axis('target').reset_index()}
