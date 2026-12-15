"""Read and align the building measurements (Notebook 01, sections 2–3).

No cloud requests, plots, model fitting or gap filling take place here.
The ingestion stage must supply the original verified Honda cache first.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
FREQ = "15min"
STEP = pd.Timedelta(FREQ)
HOURS = 0.25
PV_START = pd.Timestamp("2021-02-11", tz=TZ).tz_convert("UTC")
METERS = {
    "office_kw": ("H2.T.Z30", "office_electricity", "Office", "kW electrical"),
    "ventilation_kw": ("H2.T.Z31", "office_ventilation", "Ventilation", "kW electrical"),
    "lobby_kw": ("H2.T.Z32", "office_lobby", "Lobby", "kW electrical"),
    "pv_kw": ("H2.Z311", "office_solar_pv", "PV", "kW electrical"),
}
TARGETS = list(METERS)
NAMES = {target: info[2] for target, info in METERS.items()}
VALIDATION_METERS = ["V.Z81", "V.Z82", "H2.Z351", "H2.Z361", "V.Z84",
                     "H1.Z310", "H3.Z312", "H1.Z20"]
PV_WEATHER_SCREEN = {"site_coordinates_approx": [50.1, 8.8],
                     "night_conflict_wm2": 30, "flatline_quarters": 8,
                     "flatline_tolerance_wm2": 1, "causal": True}


def local_grid(start, end):
    """Use local calendar boundaries, but store the quarter-hour grid in UTC."""
    return pd.date_range(start, end, tz=TZ, freq=FREQ, inclusive="left").tz_convert("UTC")


# The research period is fixed; changing it would change model/evaluation results.
GRID = local_grid("2018-01-01", "2024-01-01").rename("timestamp")
DESIGN = local_grid("2022-01-01", "2023-01-01")
HISTORY = local_grid("2018-01-01", "2023-01-01")
EVALUATION = local_grid("2023-01-01", "2024-01-01")


def cache_files(data_dir):
    """Return the same 24 required file paths checked in Notebook 01."""
    data_dir = Path(data_dir)

    def meter_file(target, quantity="P", kind="corrected_resampled_15min"):
        meter, folder, _, _ = METERS[target]
        return data_dir / "measurements" / folder / f"{meter}.{quantity}_{kind}.csv.gz"

    return {
        "raw": {t: meter_file(t, kind="raw") for t in TARGETS},
        "corrected": {t: meter_file(t) for t in TARGETS},
        "counters": {t: meter_file(t, quantity="W") for t in TARGETS},
        "validation": {m: data_dir / "validation" / m / f"{m}.P_corrected_resampled_15min.csv.gz"
                       for m in VALIDATION_METERS},
        "weather": data_dir / "measurements/site_conditions/weather.csv.gz",
        "site": data_dir / "measurements/site_conditions/electricity_P.csv.gz",
        "issues": data_dir / "metadata/issues.zip",
        "metadata": data_dir / "metadata/README.md",
    }


def required_files(files):
    return [*files["raw"].values(), *files["corrected"].values(),
            *files["counters"].values(), *files["validation"].values(),
            files["weather"], files["site"], files["issues"], files["metadata"]]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_quarter_file(path, columns):
    frame = pd.read_csv(path, usecols=["datetime_utc", *columns])
    timestamps = pd.to_datetime(frame.pop("datetime_utc"), utc=True, format="ISO8601")
    frame.index = pd.DatetimeIndex(timestamps, name="timestamp")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Duplicate or unsorted timestamps: {path.name}")
    if not (frame.index == frame.index.floor(FREQ)).all():
        raise ValueError(f"Off-grid timestamps: {path.name}")
    return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def read_raw_power(path, column, sign):
    """Average finite samples per UTC quarter, without filling gaps."""
    parts = []
    previous_end = None
    rows = 0
    invalid = 0
    intervals = {}
    first_sample = None
    for chunk in pd.read_csv(path, usecols=["datetime_utc", column], chunksize=500_000):
        timestamps = pd.to_datetime(chunk["datetime_utc"], utc=True, format="ISO8601")
        if (timestamps.duplicated().any() or not timestamps.is_monotonic_increasing
                or (previous_end is not None and timestamps.iloc[0] <= previous_end)):
            raise ValueError(f"Duplicate or unsorted raw timestamps: {path.name}")
        if first_sample is None:
            first_sample = timestamps.iloc[0]
        gaps = timestamps.diff().dt.total_seconds().copy()
        if previous_end is not None:
            gaps.iloc[0] = (timestamps.iloc[0] - previous_end).total_seconds()
        development = timestamps.ge(HISTORY[0]) & timestamps.lt(EVALUATION[0])
        for seconds, count in gaps[development].dropna().value_counts().items():
            intervals[seconds] = intervals.get(seconds, 0) + count
        previous_end = timestamps.iloc[-1]
        power = pd.to_numeric(chunk[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        rows += len(chunk)
        invalid += int(power.isna().sum())
        # Sum/count across chunks so a split quarter is not averaged twice.
        parts.append(power.groupby(timestamps.dt.floor(FREQ)).agg(["sum", "count"]))
    grouped = pd.concat(parts).groupby(level=0).sum().reindex(GRID)
    count = grouped["count"].fillna(0).astype("int32")
    mean_kw = sign * grouped["sum"].div(count.where(count > 0)) / 1000
    return mean_kw, count, rows, invalid, first_sample, previous_end, intervals



def solar_elevation(index):
    midpoint = index + STEP / 2
    gamma = 2 * np.pi * (midpoint.dayofyear.to_numpy() - 1) / 365.25
    equation = 229.18 * (.000075 + .001868*np.cos(gamma) - .032077*np.sin(gamma)
                         - .014615*np.cos(2*gamma) - .040849*np.sin(2*gamma))
    declination = (.006918 - .399912*np.cos(gamma) + .070257*np.sin(gamma)
                   - .006758*np.cos(2*gamma) + .000907*np.sin(2*gamma)
                   - .002697*np.cos(3*gamma) + .00148*np.sin(3*gamma))
    minutes = midpoint.hour.to_numpy()*60 + midpoint.minute.to_numpy() + equation + 4*8.8
    hour_angle = np.deg2rad(minutes/4 - 180)
    latitude = np.deg2rad(50.1)
    sine = np.sin(latitude)*np.sin(declination) + np.cos(latitude)*np.cos(declination)*np.cos(hour_angle)
    return pd.Series(np.rad2deg(np.arcsin(np.clip(sine, -1, 1))), index=index)


def screen_irradiance(irradiance):
    """Flag implausible weather without looking ahead or filling missing values."""
    elevation = solar_elevation(irradiance.index)
    daylight = elevation > 0
    in_range = irradiance.between(-10, 1600)
    # Positive irradiance at geometric night is inconsistent with solar position.
    night_conflict = ~daylight & irradiance.ge(30)
    # A trailing two-hour window of near-identical positive readings is suspicious.
    # The first seven quarters are not retrospectively flagged by this causal rule.
    trailing = irradiance.rolling(8, min_periods=8)
    flatline = trailing.min().ge(30) & (trailing.max() - trailing.min()).le(1)
    valid = in_range & ~night_conflict & ~flatline
    screened = irradiance.clip(lower=0).where(valid)
    screened = screened.mask(valid & ~daylight, 0.0)
    return pd.DataFrame({"solar_elevation_deg": elevation, "solar_daylight": daylight,
                         "irradiance_night_conflict": night_conflict,
                         "irradiance_flatline": flatline, "pv_weather_ok": valid,
                         "pv_irradiance_wm2": screened}, index=irradiance.index)


def load_panels(data_dir):
    """Build raw/corrected panels and sampling counts from the local cache.

    Raw power is the mean of finite samples, not the publisher's corrected
    reading. Corrected readings are retained for quality and impact checks.
    Call data_validation.verify_cache before reading these files.
    """
    files = cache_files(data_dir)
    raw_panel = pd.DataFrame(index=GRID)
    corrected_panel = pd.DataFrame(index=GRID)
    raw_counts = pd.DataFrame(index=GRID)
    sampling_gaps = {}

    for target, (meter, _, _, _) in METERS.items():
        sign = -1 if target == "pv_kw" else 1
        column = meter + ".P"
        mean_kw, count, _, _, _, _, intervals = read_raw_power(
            files["raw"][target], column, sign)
        raw_panel[target] = mean_kw
        raw_counts[target] = count
        # Same development-period mode, including the notebook's tie ordering.
        gap_counts = pd.Series(intervals, dtype=float).sort_index()
        if gap_counts.empty or gap_counts.idxmax() <= 0:
            raise ValueError(f"No usable development sampling gap: {target}")
        sampling_gaps[target] = gap_counts.idxmax()
        corrected = read_quarter_file(files["corrected"][target], [column])[column]
        corrected_panel[target] = sign * corrected.reindex(GRID) / 1000

    weather = read_quarter_file(files["weather"],
                                ["WeatherStation.Weather.Ta", "WeatherStation.Weather.Igm"])
    weather = weather.rename(columns={"WeatherStation.Weather.Ta": "temperature_c",
                                      "WeatherStation.Weather.Igm": "irradiance_wm2"})
    site = read_quarter_file(files["site"], ["total", "PV", "CHP"])
    context = weather.reindex(GRID).copy()
    context = context.join(screen_irradiance(context.irradiance_wm2))
    context["net_kw"] = site["total"].reindex(GRID) / 1000
    context["site_pv_kw"] = -site["PV"].reindex(GRID) / 1000
    context["chp_kw"] = -site["CHP"].reindex(GRID) / 1000
    raw_panel = raw_panel.join(context)
    corrected_panel = corrected_panel.join(context)
    return raw_panel, corrected_panel, raw_counts, sampling_gaps


def align_external_factors(index, external_tables):
    """Align verified hourly prices and quarter-hour carbon (Notebook 04).

    Prices repeat within their UTC hour. Missing factors remain missing.
    This prepares inputs only; no energy, financial or carbon impact is
    calculated until the evaluation stage.
    """
    result = pd.DataFrame(index=index)
    for col, name, freq in [("price_eur_kwh", "electricity_prices", "1h"),
                            ("carbon_kg_kwh", "carbon_intensity", "15min")]:
        if name not in external_tables:
            raise FileNotFoundError(f"Missing verified external data: {name}")
        values = external_tables[name].set_index("timestamp")[col]
        result[col] = values.reindex(index.floor(freq)).to_numpy()
    return result
