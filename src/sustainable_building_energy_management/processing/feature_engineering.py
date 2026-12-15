"""Causal day-ahead and historical-reference features from Notebook 02.

Office and Lobby use features available at 18:00 on the previous local day.
Ventilation uses local weekly slots; PV uses screened measured irradiance
and is a delayed weather-conditioned reference, not a day-ahead forecast.
No models are fitted here.
"""

import numpy as np
import pandas as pd
from dateutil.easter import easter

from .data_preprocessing import TZ, STEP, TARGETS, PV_START, EVALUATION

WEEKS = ["lag_7d", "lag_14d", "lag_21d", "lag_28d"]
BASE_INPUTS = ["daily_safe", *WEEKS]
TEST_START = EVALUATION[0]
WEATHER_DELAY = STEP + pd.Timedelta(hours=1)
WEATHER_COLUMNS = ["solar_elevation_deg", "solar_daylight", "irradiance_night_conflict",
                   "irradiance_flatline", "pv_weather_ok", "pv_irradiance_wm2"]
OFFICE_FEATURES = ["hour_sin", "hour_cos", "weekday", "workday", "holiday",
                   "year_sin", "year_cos", "lag_7d", "weekly_median",
                   "daily_safe", "latest_completed", "mean_preissue_24h"]
LOBBY_GROUPS = ["calendar", "lags", "profiles", "rolling", "schedule", "regime"]


def utc(value):
    """Interpret a local calendar date as UTC (also accepts NumPy strings)."""
    return pd.Timestamp(str(value), tz=TZ).tz_convert("UTC")


def grid(start, end):
    return pd.date_range(utc(start), utc(end), freq=STEP, inclusive="left", name="timestamp")


def wall(index):
    return index.tz_convert(TZ).tz_localize(None)


def origins(index):
    return (wall(index).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=18)
            ).tz_localize(TZ).tz_convert("UTC")


def cutoff(start):
    return origins(pd.DatetimeIndex([utc(start)]))[0] - STEP


def profile_key(index, weekday=False):
    local = index.tz_convert(TZ)
    day = local.dayofweek if weekday else (local.dayofweek >= 5).astype(int)
    return 384 * day + 96 * ((local.month % 12) // 3) + local.hour * 4 + local.minute // 15


def schedule(local):
    holidays = []
    for year in range(local.year.min()-1, local.year.max()+1):
        holidays.extend(pd.Timestamp(year, month, day) for month, day in
                        [(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)])
        holidays.extend(pd.Timestamp(easter(year)) + pd.Timedelta(days=offset)
                        for offset in (-2, 1, 39, 50, 60))
    dates = local.normalize()
    return dates.isin(holidays), (dates + pd.Timedelta(days=1)).isin(holidays), (
        dates - pd.Timedelta(days=1)).isin(holidays)


def make_features(y, index):
    local = wall(index)
    issue = origins(index)
    anchor = issue - STEP

    def lag(days):
        return (local - pd.Timedelta(days=days)).tz_localize(TZ, ambiguous="NaT",
                                                              nonexistent="NaT").tz_convert("UTC")

    def take(series, past=anchor, delay=STEP):
        assert ((past + delay <= issue) | past.isna()).all()
        return series.reindex(past).to_numpy()

    columns = {}
    groups = {}

    def add(group, values):
        assert not columns.keys() & values.keys()
        groups[group] = list(values)
        columns.update(values)

    hour = local.hour + local.minute/60
    holidays, before_holiday, after_holiday = schedule(local)
    add("calendar", dict(hour_sin=np.sin(2*np.pi*hour/24), hour_cos=np.cos(2*np.pi*hour/24),
                         weekday=local.dayofweek, year_sin=np.sin(2*np.pi*local.dayofyear/365.25),
                         year_cos=np.cos(2*np.pi*local.dayofyear/365.25),
                         is_weekend=local.dayofweek >= 5,
                         workhour=(local.dayofweek < 5) & (hour >= 7) & (hour < 19),
                         shutdown_proxy=((local.month == 12) & (local.day >= 24))
                         | ((local.month == 1) & (local.day <= 2))))
    add("schedule", dict(holiday=holidays, workday=(local.dayofweek < 5) & ~holidays,
                         before_holiday=before_holiday, after_holiday=after_holiday,
                         local_hour=hour, elapsed_hours=(index-issue).total_seconds()/3600))
    yesterday = lag(1)
    safe = yesterday.where(yesterday + STEP <= issue, lag(2))
    add("lags", dict(daily_safe=take(y, safe),
                     **{f"lag_{d}d": take(y, lag(d)) for d in (2, 3, 7, 14, 21, 28)}))
    weekly = pd.DataFrame({key: columns[key] for key in WEEKS}, index=index)
    daily = pd.DataFrame({f"d{d}": take(y, lag(d)) for d in range(2, 8)}, index=index)
    add("profiles", dict(seasonal_mean=weekly.mean(axis=1), weekly_count=weekly.count(axis=1),
                         weekly_median=weekly.median(axis=1), daily_profile=daily.median(axis=1),
                         daily_profile_count=daily.count(axis=1)))
    last = pd.Series(y.index, index=y.index).where(y.notna()).ffill()
    age = (issue - pd.DatetimeIndex(last.reindex(anchor)) - STEP).total_seconds()/3600
    add("rolling", dict(latest_completed=take(y), hours_since_measurement=age,
                        **{f"mean_preissue_{h}h": take(y.rolling(h*4, min_periods=h*2).mean())
                           for h in (2, 24, 168)}))
    recent = {}
    for h in (24, 72, 168, 672):
        roll = y.rolling(h*4, min_periods=h)
        recent.update({f"mean_{h}h": take(roll.mean()), f"std_{h}h": take(roll.std()),
                       f"coverage_{h}h": take(y.notna().rolling(h*4, min_periods=1).mean())})
    recent["shift_24h_vs_168h"] = recent["mean_24h"] - recent["mean_168h"]
    recent["shift_weekly"] = columns["lag_7d"] - weekly.iloc[:, 1:].median(axis=1)
    add("regime", recent)
    return pd.DataFrame(columns, index=index, dtype=np.float32), groups


def weekly_lags(y, index):
    # Match the same local weekday and quarter, even across a clock change.
    local = wall(index)
    columns = {}
    for days in (7, 14, 21, 28):
        past = (local - pd.Timedelta(days=days)).tz_localize(
            TZ, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
        assert ((past + STEP <= index) | past.isna()).all()
        columns[f"lag_{days}d"] = y.reindex(past).to_numpy()
    return pd.DataFrame(columns, index=index)


def prepare_features(raw, quality):
    """Create exactly the model inputs used by Notebook 02.

    Keep negative readings within the accepted tolerance in causal signals.
    The observed monitoring view is clipped to nonnegative power. Never use
    retrospective accounting flags to construct predictor features.
    """
    flags = {t: quality.loc[quality.target.eq(t)].set_index("timestamp").sort_index()
             for t in TARGETS}
    for target, q in flags.items():
        if not q.index.equals(raw.index):
            raise ValueError(f"Misaligned quality flags: {target}")
        expected = q.operational_ok & (raw.index < TEST_START)
        if target == "pv_kw":
            expected &= raw.index >= PV_START
        if not expected.equals(q.development_ok):
            raise ValueError(f"Incorrect development mask: {target}")

    signals = raw[TARGETS].copy()
    for target in TARGETS:
        signals[target] = signals[target].where(flags[target].operational_ok)
    signals.loc[signals.index < PV_START, "pv_kw"] = np.nan

    actual = pd.DataFrame({t: raw[t].where(flags[t].operational_ok & ~flags[t].material_negative)
                           .clip(lower=0) for t in TARGETS}, index=raw.index)
    actual = actual.replace([np.inf, -np.inf], np.nan)
    actual.loc[actual.index < PV_START, "pv_kw"] = np.nan

    weather = raw[["temperature_c", "irradiance_wm2", *WEATHER_COLUMNS]].copy()
    weather["raw_irradiance_wm2"] = weather.irradiance_wm2
    weather["irradiance_wm2"] = weather.pv_irradiance_wm2
    if not weather.loc[~weather.pv_weather_ok, "irradiance_wm2"].isna().all():
        raise ValueError("Invalid weather must not enter PV features.")

    feature_data = {t: make_features(signals[t], raw.index) for t in ("office_kw", "lobby_kw")}
    lobby_features = [c for group in LOBBY_GROUPS for c in feature_data["lobby_kw"][1][group]]
    features = {"office_kw": OFFICE_FEATURES.copy(), "ventilation_kw": WEEKS.copy(),
                "lobby_kw": lobby_features, "pv_kw": ["irradiance_wm2"]}
    if len(lobby_features) != 45 or len(features["office_kw"]) != 12:
        raise ValueError("Unexpected feature count.")
    return {"flags": flags, "signals": signals, "actual": actual, "weather": weather,
            "feature_data": feature_data, "features": features}


def training_mask(signals, flags, target, start, adaptive=False):
    """Use the same issue-time cutoffs and expanding training history."""
    end = cutoff(start)
    mask = np.asarray(signals.index + STEP <= end)
    if not adaptive:
        mask &= flags[target].development_ok.to_numpy()
    return mask & signals[target].notna().to_numpy()


def fit_profile(y):
    grouped = y.groupby(profile_key(y.index))
    return grouped.median().where(grouped.count() >= 8), y.median()


def transform(bundle, x):
    frame = x[bundle["columns"]]
    if bundle["imputation"] is not None:
        profiles, median = bundle["imputation"]
        frame = frame.fillna(profiles.reindex(profile_key(frame.index)).set_axis(frame.index)).fillna(median)
    return frame.to_numpy(dtype=np.float32)


def fit_office_imputation(train, columns):
    """Fit the Office fallback values using only the supplied training fold."""
    grouped = train[columns].groupby(profile_key(train.index))
    return grouped.median().where(grouped.count() >= 8), train[columns].median().fillna(0)
