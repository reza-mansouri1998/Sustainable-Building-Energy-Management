"""Honda Office Building — Sustainable Building Energy Management dashboard.

From the project root (with the project environment activated):
    python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage all
    python -m streamlit run app.py

The dashboard reads only artifacts/application_runs. It never trains models,
executes notebooks, contacts Supabase or writes analytical artifacts.
"""

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "artifacts" / "application_runs"
STAGES = ("processing", "forecasting", "anomaly_detection", "financial_environmental", "evaluation")
NAMES = {"office_kw": "Office", "ventilation_kw": "Ventilation", "lobby_kw": "Lobby", "pv_kw": "Solar PV"}
# Palette sampled from the reference image; darker rose keeps dashed lines readable.
PEACH, ICE, MIST, STEEL, NAVY = "#FDD6CD", "#B0CBE6", "#A5B5D2", "#496995", "#1E3156"
ROSE, PALE_ICE = "#B66B64", "#E8EFF8"
COLORS = dict(zip(NAMES, [STEEL, NAVY, MIST, PEACH]))
NEUTRAL, ALERT = STEEL, PEACH
METRICS = {"allocated_kwh": ("Potential grid electricity reduction", "kWh"),
           "cost_eur": ("Estimated wholesale cost impact", "€"),
           "carbon_kg": ("Estimated CO₂ impact", "kg CO₂")}

st.set_page_config(page_title="Honda Office Building | Energy Management", page_icon="⚡", layout="wide")
st.markdown("""
<style>
/* Let Streamlit manage page, sidebar and text colors in both themes. */
.block-container {max-width:1450px; padding-top:2rem; padding-bottom:3rem;}
[data-testid="stMetric"] {border:1px solid rgba(165, 181, 210, .55);
    border-radius:12px; padding:16px 18px;}
[data-testid="stMetricValue"] {font-size:clamp(1.25rem,2.1vw,2rem);}
h1,h2,h3 {letter-spacing:-.025em;}
.hero {background:linear-gradient(112deg,#1E3156,#496995); color:white;
    border-radius:16px; padding:28px 30px; margin-bottom:22px;}
.hero h1 {color:white; font-size:clamp(1.65rem,3vw,2.45rem); margin:7px 0 10px;}
.hero p {color:#E8EFF8; margin:0; max-width:860px; line-height:1.55;}
.hero.compact {padding:16px 24px; margin-bottom:12px;}
.hero.compact h1 {font-size:clamp(1.2rem,2.4vw,1.8rem); margin:4px 0;}
.eyebrow {color:#FDD6CD; font-size:.75rem; font-weight:700; letter-spacing:.14em;}
</style>
""", unsafe_allow_html=True)


# ---------------------------- Data access ----------------------------------

def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_manifests():
    """Use completed application receipts; reject stale stage combinations."""
    manifests, hashes = {}, {}
    for stage in STAGES:
        path = RUNS / stage / "manifest.json"
        raw = path.read_bytes()
        receipt = json.loads(raw)
        if receipt.get("stage") != stage or receipt.get("status") != "complete":
            raise ValueError(f"Incomplete application stage: {stage}")
        if not isinstance(receipt.get("artifacts"), dict) or not receipt["artifacts"]:
            raise ValueError(f"Missing artifact receipt for {stage}")
        manifests[stage] = receipt
        hashes[stage] = hashlib.sha256(raw).hexdigest()
    forecast, anomaly = manifests["forecasting"], manifests["anomaly_detection"]
    if (forecast.get("processing_manifest_sha256") != hashes["processing"]
            or anomaly.get("processing_manifest_sha256") != hashes["processing"]
            or anomaly.get("forecast_manifest_sha256") != hashes["forecasting"]):
        raise ValueError("Processing, forecasting and anomaly results belong to different runs.")
    for stage, parents in [("financial_environmental", STAGES[:3]), ("evaluation", STAGES[:4])]:
        links = manifests[stage].get("upstream_manifest_sha256", {})
        if any(links.get(parent) != hashes[parent] for parent in parents):
            raise ValueError(f"Stale upstream reference in {stage}.")
    return manifests


@st.cache_data(show_spinner=False)
def read_verified(path, expected_hash, signature, columns=None):
    """Cache by receipt and file metadata; verify every displayed file on load."""
    path = Path(path)
    if sha256(path) != expected_hash:
        raise ValueError(f"Artifact checksum mismatch: {path.name}")
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".parquet":
        value = pd.read_parquet(path, columns=list(columns) if columns else None)
    else:
        value = pd.read_csv(path, usecols=list(columns) if columns else None)
    if (path.stat().st_size, path.stat().st_mtime_ns) != signature:
        raise ValueError(f"Artifact changed while reading: {path.name}. Reload after the run finishes.")
    return value


def artifact(manifests, stage, name, columns=None):
    path = RUNS / stage / name
    expected = manifests[stage]["artifacts"].get(name)
    if not expected:
        raise ValueError(f"File is not listed in the completed {stage} receipt: {name}")
    stat = path.stat()
    return read_verified(str(path), expected, (stat.st_size, stat.st_mtime_ns),
                         tuple(columns) if columns else None)


def ordered(frame, key="target"):
    """Show systems in the same order as the notebooks."""
    frame = frame.copy()
    frame["system"] = frame[key].map(NAMES)
    if frame["system"].isna().any():
        raise ValueError(f"Unknown system in {key}")
    frame["_order"] = frame[key].map({t: i for i, t in enumerate(NAMES)})
    return frame.sort_values("_order").drop(columns="_order")


def primary_rows(frame, scenario):
    result = frame.loc[frame.scenario.eq(scenario)].copy()
    if result.empty:
        raise ValueError(f"Missing impact scenario: {scenario}")
    return result


def num(value, decimals=2, suffix="", prefix=""):
    if value is None or pd.isna(value) or not np.isfinite(float(value)):
        return "Not available"
    return f"{prefix}{float(value):,.{decimals}f}{suffix}"


def pct(value, decimals=1):
    return num(None if value is None else float(value) * 100, decimals, "%")


def metric_cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def table(frame, names, formats=None):
    """Format numbers for display while preserving numeric sorting and precision."""
    view = frame[list(names)].rename(columns=names).copy()
    config = {}
    for col, fmt in (formats or {}).items():
        if callable(fmt):  # Only for text labels, such as verification status.
            view[col] = view[col].map(fmt)
        elif fmt in ("percent1", "percent2"):
            view[col] = view[col] * 100
            config[col] = st.column_config.NumberColumn(format="%.1f%%" if fmt == "percent1" else "%.2f%%")
        else:
            config[col] = st.column_config.NumberColumn(format=fmt)
    st.dataframe(view, hide_index=True, use_container_width=True, column_config=config)

# ---------------------------- Visuals --------------------------------------

def style(fig, height=360, ytitle=None, xtitle=None, legend=True):
    # Remove Plotly's default template so Streamlit supplies theme-aware colors.
    # Keep layout geometry and explicit system colors independent of the theme.
    fig.update_layout(template=None, height=height,
                      font=dict(size=13),
                      margin=dict(l=56, r=28, t=30, b=62), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(title_text=xtitle, showgrid=False, automargin=True)
    fig.update_yaxes(title_text=ytitle, automargin=True)
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, theme="streamlit",
                    config={"displaylogo": False, "scrollZoom": False})


def asset_bar(frame, field, label, unit, decimals=1):
    # Horizontal bars keep long system names and values readable on narrow screens.
    fig = go.Figure(go.Bar(y=frame.system, x=frame[field], orientation="h",
                           marker_color=frame.target.map(COLORS), marker_line_color=STEEL, marker_line_width=.8,
                           text=[num(v, decimals) if pd.notna(v) else "" for v in frame[field]],
                           textposition="outside", textangle=0, cliponaxis=False,
                           hovertemplate=f"%{{y}}<br>{label}: %{{x:,.2f}} {unit}<extra></extra>"))
    style(fig, 280, xtitle=unit, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, zeroline=True)
    fig.update_layout(margin=dict(l=12, r=65, t=16, b=42))
    finite = frame[field].dropna()
    if not finite.empty:
        lo, hi = min(0, finite.min()), max(0, finite.max())
        span = hi - lo or 1
        fig.update_xaxes(range=[lo - .18 * span if lo < 0 else 0, hi + .26 * span])
    return fig

def impact_chart(frame, field, title, unit):
    st.markdown(f"#### {title}")
    show(asset_bar(frame, field, title, unit))
    valid = frame.dropna(subset=[field])
    if not valid.empty:
        top = valid.loc[valid[field].idxmax()]
        st.caption(f"Largest recorded estimate: {top.system} ({num(top[field], 2)} {unit}).")
    else:
        st.caption("No usable estimate is available.")


def section(title, text):
    st.header(title)
    st.write(text)


def date_window(frame, zone, key, initial=None):
    """Filter by local calendar dates without changing the saved UTC timestamps."""
    local = frame.timestamp.dt.tz_convert(zone)
    first, last = local.min().date(), local.max().date()
    start = min(max(initial or first, first), last)
    end = min(start + timedelta(days=6), last)
    dates = st.date_input("Date range (building local time)", (start, end),
                          min_value=first, max_value=last, key=key)
    if not isinstance(dates, (tuple, list)) or len(dates) != 2:
        st.info("Select both a start and an end date.")
        return frame.iloc[0:0]
    lo, hi = dates
    if lo > hi:
        st.info("The end date must be on or after the start date.")
        return frame.iloc[0:0]
    lower = pd.Timestamp(lo, tz=zone).tz_convert("UTC")
    upper = pd.Timestamp(hi + timedelta(days=1), tz=zone).tz_convert("UTC")
    return frame.loc[frame.timestamp.ge(lower) & frame.timestamp.lt(upper)].sort_values("timestamp")


def power_chart(frame, target, zone, with_alerts=False, baseline=None):
    # The x-axis displays building-local wall time, while hover labels retain the
    # UTC offset to distinguish repeated clock times when daylight saving ends.
    # Keep the original UTC row order and do not alter any source timestamps.
    fig = go.Figure()
    def add_line(data, field, name, color, width, dash="solid"):
        local = data.timestamp.dt.tz_convert(zone)
        fig.add_scattergl(x=local.dt.tz_localize(None), y=data[field], mode="lines", name=name,
                          customdata=local.dt.strftime("%d %b %Y, %H:%M %Z (UTC%z)"),
                          hovertemplate="%{customdata}<br>%{y:,.2f} kW<extra>" + name + "</extra>",
                          line=dict(color=color, width=width, dash=dash), connectgaps=False)
    add_line(frame, "observed_kw", "Actual", STEEL, 1.7)
    add_line(frame, "expected_kw", "Expected", ROSE, 1.7, "dash")
    if baseline is not None:
        add_line(baseline, "expected_kw", "Previous week", MIST, 1.2, "dot")
    if with_alerts:
        alerts = frame.loc[frame.alert]
        local = alerts.timestamp.dt.tz_convert(zone)
        fig.add_scattergl(x=local.dt.tz_localize(None), y=alerts.observed_kw, mode="markers", name="Flagged interval",
                          customdata=local.dt.strftime("%d %b %Y, %H:%M %Z (UTC%z)"),
                          hovertemplate="%{customdata}<br>%{y:,.2f} kW<extra>Alert</extra>",
                          marker=dict(color=ALERT, size=6, opacity=.95, line=dict(color=NAVY, width=1)))
    # Independent hover avoids mixing the two occurrences of a repeated local hour.
    fig.update_layout(hovermode="closest")
    return style(fig, 430, "Power (kW)", f"Building local time ({zone})")


def confusion_plot(frame):
    fig = make_subplots(rows=2, cols=2, subplot_titles=frame.system.tolist(),
                        horizontal_spacing=.18, vertical_spacing=.22)
    # Color represents the type of decision, not its frequency. Actual counts
    # stay separate and are used for annotations and hover information.
    labels = [["Correct normal", "False alarm"], ["Missed anomaly", "Correct anomaly"]]
    for i, row in enumerate(frame.itertuples(index=False)):
        r, c = divmod(i, 2)
        counts = [[int(row.TN), int(row.FP)], [int(row.FN), int(row.TP)]]
        text = [[f"{v:,}<br>{labels[j][k]}" for k, v in enumerate(line)] for j, line in enumerate(counts)]
        fig.add_trace(go.Heatmap(z=[[0, 1], [1, 0]], zmin=0, zmax=1,
                                 x=["Normal", "Anomaly"], y=["Normal", "Anomaly"],
                                 colorscale=[[0, ICE], [1, PALE_ICE]], showscale=False,
                                 text=text, texttemplate="%{text}", textfont=dict(size=14, color=NAVY),
                                 customdata=counts,
                                 hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Intervals: %{customdata:,}<extra></extra>"),
                      row=r+1, col=c+1)
        fig.update_yaxes(autorange="reversed", title_text="Actual", row=r+1, col=c+1)
        fig.update_xaxes(title_text="Predicted", row=r+1, col=c+1)
    return style(fig, 565, "Actual", "Predicted", legend=False)

# ---------------------------- Dashboard pages ------------------------------

def overview(m, summary):
    section("Energy at a glance", "This study covers office and lobby electricity use, ventilation and solar generation at the Honda R&D Europe office building. Thermal heating and cooling are outside the scope.")
    scope = summary["scenario"]
    assets = ordered(primary_rows(artifact(m, "financial_environmental", "asset_summary.csv"), scope)).reset_index(drop=True)
    counts = artifact(m, "anomaly_detection", "historical_summary.csv")
    metric_cards([("Potential grid electricity reduction", num(summary["potential_grid_import_reduction_kwh"], 1, " kWh")),
                  ("Estimated wholesale cost impact", num(summary["wholesale_cost_eur"], prefix="€")),
                  ("Estimated CO₂ impact", num(summary["grid_associated_co2_kg"], 1, " kg")),
                  ("Unusual energy events", num(counts.events.sum(), 0))])
    st.caption(f"Combined {summary['year']} estimate for all four systems. Usable site-wide data: {pct(summary['coverage'])}. Potential impact, not measured savings.")
    total = assets.allocated_kwh.sum(min_count=1)
    if pd.notna(total) and total > 0:
        top = assets.loc[assets.allocated_kwh.idxmax()]
        st.write(f"**Main finding:** {top.system} accounts for {pct(top.allocated_kwh / total)} of the estimated grid electricity reduction. It is the first system worth investigating by energy impact.")
    left, right = st.columns([1.45, 1])
    with left:
        impact_chart(assets, "allocated_kwh", "Where is the potential energy impact?", "kWh")
    with right:
        st.markdown("#### How much data could we use?")
        st.metric("Usable data for impact estimates", pct(summary["coverage"]))
        st.progress(float(np.clip(summary["coverage"], 0, 1)))
        st.write("The impact estimate uses intervals where all four systems and the grid meter meet the shared data-quality rules. Missing periods are not extrapolated.")
        st.markdown("**What is an anomaly?**")
        st.write("Power use above its expected level, or solar generation below its expected level. An alert is a reason to investigate, not proof of a fault.")
    st.markdown("#### Where should a building manager look first?")
    priorities = ordered(artifact(m, "evaluation", "review_priorities.csv")).sort_values("allocated_kwh", ascending=False).head(5)
    if priorities.empty:
        st.info("No positive-impact events are available for this run.")
    else:
        priorities["start"] = pd.to_datetime(priorities.start, utc=True).dt.tz_convert(m["processing"]["local_timezone"]).dt.strftime("%Y-%m-%d %H:%M %Z")
        table(priorities, {"system":"System", "start":"Start (local)", "duration_hours":"Duration (h)",
                          "allocated_kwh":"Potential reduction (kWh)", "cost_eur":"Cost exposure (€)"},
              {"Duration (h)":"%.1f", "Potential reduction (kWh)":"%,.1f", "Cost exposure (€)":"%,.2f"})
        st.caption("Ranked by estimated reduction after accounting for actual grid imports.")
        leading = priorities.system.value_counts()
        st.write(f"{leading.index[0]} accounts for {int(leading.iloc[0])} of the {len(priorities)} events shown above.")
    st.caption("Explore Forecasting, Anomalies and Impact for the supporting results.")


def forecasting(m, summary):
    section("Expected electricity behaviour", "A reference model estimates how much power each system would normally use or generate. Comparing it with measurements helps identify unusual behaviour.")
    metrics = ordered(artifact(m, "evaluation", "forecast_evaluation.csv"))
    target = st.selectbox("Choose a system", list(NAMES), format_func=NAMES.get, key="forecast_system")
    row = metrics.set_index("target").loc[target]
    st.markdown(f"**Selected reference:** {row.reference}")
    explanations = {"office_kw":"Day-ahead reference using past consumption and calendar information.",
                    "ventilation_kw":"Median of readings at the same local time in the previous four weeks.",
                    "lobby_kw":"Day-ahead reference using historical and calendar features.",
                    "pv_kw":"Weather-conditioned reference using delayed measured irradiance, not an issued day-ahead weather forecast."}
    st.caption(explanations[target])
    metric_cards([("Average absolute error (MAE)", num(row.mae_kw, 2, " kW")),
                  ("Root mean square error", num(row.rmse_kw, 2, " kW")),
                  ("R² score", num(row.r2, 3)), ("Forecast coverage", pct(row.coverage))])
    st.caption(f"{summary['year']} full usable cohort; these scores do not change with the chart date filter. Lower errors and R² closer to 1 are better.")
    if target == "pv_kw":
        regimes = artifact(m, "evaluation", "regime_metrics.csv")
        daylight = regimes.loc[regimes.target.eq(target) & regimes.regime.eq("valid daylight")]
        if len(daylight) != 1:
            raise ValueError("Missing or duplicate PV daylight metrics.")
        day = daylight.iloc[0]
        st.markdown("#### How accurate is solar generation during daylight?")
        metric_cards([("Daylight MAE", num(day.mae, 2, " kW")),
                      ("Daylight RMSE", num(day.rmse, 2, " kW")), ("Daylight R²", num(day.r2, 3))])
        st.caption("The annual score includes night and low-light periods. Daylight results show performance when solar generation matters most. The reference uses delayed measured irradiance, not a day-ahead weather forecast.")
    with st.expander("What do the forecasting scores mean?"):
        st.write("**MAE:** average size of prediction errors. **RMSE:** error that gives greater weight to large mistakes. **R²:** how well predictions explain variation in measured power (1 is perfect; negative values are possible). **Coverage:** share of intervals with both a usable measurement and prediction.")
    frame = artifact(m, "forecasting", "comparison_forecasts.parquet",
                     ["timestamp", "target", "role", "split", "observed_kw", "expected_kw"])
    frame = frame.loc[frame.target.eq(target) & frame.split.eq("test")].copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    selected = frame.loc[frame.role.eq("selected")]
    if selected.empty:
        raise ValueError("No retrospective predictions found for this system.")
    view = date_window(selected, m["processing"]["local_timezone"], f"forecast_dates_{target}")
    if not view.empty:
        baseline = frame.loc[frame.role.eq("weekly_persistence") & frame.timestamp.isin(view.timestamp)].sort_values("timestamp") if st.checkbox("Show previous-week baseline", key="forecast_baseline") else None
        show(power_chart(view, target, m["processing"]["local_timezone"], baseline=baseline))
        st.caption("15-minute power readings. Gaps indicate unavailable values; missing readings are not filled. Solar PV shows generation rather than consumption. Hover shows the local UTC offset, including repeated clock times when daylight saving ends.")
    st.markdown("#### Is the selected model better than a simple baseline?")
    fig = go.Figure()
    fig.add_bar(x=metrics.system, y=metrics.baseline_mae_kw, name="Previous week", marker_color=ICE, marker_line_color=STEEL, marker_line_width=.8)
    fig.add_bar(x=metrics.system, y=metrics.matched_mae_kw, name="Selected reference", marker_color=STEEL)
    fig.update_layout(barmode="group")
    show(style(fig, 350, "MAE (kW)"))
    st.caption("Both methods are compared on the same available observations. A shorter bar means smaller average error.")
    valid = metrics.dropna(subset=["matched_mae_kw", "baseline_mae_kw"])
    better = valid.matched_mae_kw.lt(valid.baseline_mae_kw)
    st.write(f"**Result:** the selected reference has lower average error for {int(better.sum())} of {len(valid)} comparable systems in {summary['year']}.")
    vent = valid.loc[valid.target.eq("ventilation_kw")]
    if len(vent) == 1:
        v = vent.iloc[0]
        if v.matched_mae_kw > v.baseline_mae_kw:
            st.write(f"Ventilation is an exception: its four-week median has an MAE of {num(v.matched_mae_kw)} kW versus {num(v.baseline_mae_kw)} kW for the previous-week baseline. It performed better in 2022 development and was retained for consistent anomaly evaluation; this does not establish that it is the best forecasting method.")
    table(metrics, {"system":"System", "reference":"Selected model", "mae_kw":"MAE (kW)", "rmse_kw":"RMSE (kW)",
                    "r2":"R²", "coverage":"Coverage"},
          {"MAE (kW)":"%.2f", "RMSE (kW)":"%.2f", "R²":"%.3f", "Coverage":"percent1"})


def anomalies(m, summary):
    section("Unusual energy behaviour", "The detector flags unexpected excess consumption or missing solar generation. Consecutive flagged readings form an event.")
    target = st.selectbox("Choose a system", list(NAMES), format_func=NAMES.get, key="anomaly_system")
    scores = artifact(m, "evaluation", "anomaly_evaluation.csv").set_index("target").loc[target]
    st.markdown(f"**Selected detector:** {scores.detector}")
    descriptions = {"office_kw":"Flags large deviations compared with historical readings under similar conditions.",
                    "ventilation_kw":"Flags deviations above a cutoff learned from historical data, calibrated to a reference alert rate.",
                    "lobby_kw":"Uses DBSCAN to compare deviations with groups of typical historical observations.",
                    "pv_kw":"Uses DBSCAN to compare deviations with typical solar generation behaviour during suitable light conditions."}
    st.caption(descriptions[target])
    metric_cards([("Historical events", num(scores.events,0)), ("Flagged intervals", num(scores.flagged,0)),
                  ("Monitoring coverage", pct(scores.monitoring_coverage)), ("Alert rate when active", pct(scores.alert_rate))])
    st.caption("Full-year historical detections. Each interval is 15 minutes; consecutive flagged readings form one event. Coverage and alert rate are not classification accuracy.")
    events = artifact(m, "anomaly_detection", "anomaly_events.parquet")
    events = events.loc[events.target.eq(target)].copy()
    events["start"] = pd.to_datetime(events.start, utc=True)
    events["end"] = pd.to_datetime(events.end, utc=True)
    zone = m["processing"]["local_timezone"]
    frame = artifact(m, "anomaly_detection", "anomaly_results.parquet",
                     ["timestamp","target","observed_kw","expected_kw","alert","detector_active"])
    frame = frame.loc[frame.target.eq(target)].copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    initial = None
    if not events.empty and events.point_kwh.notna().any():
        initial = events.loc[events.point_kwh.idxmax(),"start"].tz_convert(zone).date()
    view = date_window(frame, zone, f"anomaly_dates_{target}", initial)
    if not view.empty:
        show(power_chart(view, target, zone, with_alerts=True))
        st.caption(f"{int(view.alert.sum()):,} flagged intervals in the selected window. Peach markers are alerts, not confirmed faults. Hover shows the local UTC offset.")
        lower, upper = view.timestamp.min(), view.timestamp.max() + pd.Timedelta(minutes=15)
        visible = events.loc[events.start.lt(upper) & events.end.gt(lower)].sort_values("start").copy()
        st.markdown("#### Events overlapping the selected dates")
        if visible.empty:
            st.info("No events overlap these dates.")
        else:
            for col in ["start", "end"]:
                visible[col] = visible[col].dt.tz_convert(zone).dt.strftime("%Y-%m-%d %H:%M %Z")
            table(visible, {"start":"Start (local)", "end":"End (local)",
                            "duration_hours":"Duration (h)", "peak_excess_kw":"Peak deviation (kW)",
                            "point_kwh":"Estimated abnormal energy (kWh)", "event_id":"Event ID"},
                  {"Duration (h)":"%.2f", "Peak deviation (kW)":"%.2f", "Estimated abnormal energy (kWh)":"%,.2f"})
            st.caption("The event energy is the full detected deviation, before the site grid-import cap. It is not necessarily recoverable energy.")
    st.markdown("#### How often were intervals flagged?")
    monthly = artifact(m, "anomaly_detection", "monthly_alerts.csv")
    monthly = monthly.loc[monthly.target.eq(target)].sort_values("month")
    display = st.radio("Monthly view", ["Flagged intervals", "Alert rate (%)"], horizontal=True, key="monthly_alert_view")
    rate = monthly.flagged.div(monthly.monitored.where(monthly.monitored.gt(0))) * 100
    values = monthly.flagged if display == "Flagged intervals" else rate
    fig = go.Figure(go.Bar(x=monthly.month.astype(str), y=values, marker_color=COLORS[target], marker_line_color=STEEL, marker_line_width=.8,
                          customdata=monthly[["flagged", "monitored"]].to_numpy(),
                          hovertemplate="%{x}<br>Flagged: %{customdata[0]:,}<br>Monitored: %{customdata[1]:,}<br>" +
                          ("Alert rate: %{y:.2f}%" if display == "Alert rate (%)" else "") + "<extra></extra>"))
    fig.update_xaxes(type="category")
    show(style(fig, 310, display, legend=False))
    st.caption("Full-year results for this system. Alert rate is flagged intervals divided by monitored intervals; months without monitored data have no rate. Solar PV is not actively monitored in low-light periods.")



def impact(m, summary):
    section("Financial and environmental impact", "What could the detected deviations mean for electricity imported from the grid, wholesale electricity cost and grid-associated emissions?")
    scope = summary["scenario"]
    assets = ordered(primary_rows(artifact(m, "financial_environmental", "asset_summary.csv"), scope)).reset_index(drop=True)
    metric_cards([("Potential grid electricity reduction", num(summary["potential_grid_import_reduction_kwh"], 1, " kWh")),
                  ("Estimated wholesale cost impact", num(summary["wholesale_cost_eur"], prefix="€")),
                  ("Estimated CO₂ impact", num(summary["grid_associated_co2_kg"], 1, " kg"))])
    st.caption(f"{summary['year']} combined estimate · Eligible time coverage {pct(summary['coverage'])} · Price factor coverage (by energy) {pct(summary.get('price_energy_coverage'))} · Carbon factor coverage (by energy) {pct(summary.get('carbon_energy_coverage'))}.")
    st.markdown("#### Impact by system")
    for field, (label, unit) in METRICS.items():
        impact_chart(assets, field, label, unit)
    table(assets, {"system":"System", "potential_kwh":"Identified deviation (kWh)",
                   "allocated_kwh":"Potential reduction (kWh)", "cost_eur":"Cost exposure (€)", "carbon_kg":"CO₂ (kg)"},
          {name:"%,.2f" for name in ["Identified deviation (kWh)", "Potential reduction (kWh)", "Cost exposure (€)", "CO₂ (kg)"]})
    st.caption("Totals use unrounded values, so displayed rows can differ slightly when added together.")
    deviation = assets.potential_kwh.sum(min_count=1)
    allocated = assets.allocated_kwh.sum(min_count=1)
    st.write(f"**Why are the energy totals different?** The detected deviation on eligible intervals is {num(deviation)} kWh. After limiting potential reductions to actual electricity imported from the grid, the estimate is {num(allocated)} kWh. This avoids counting the same grid electricity twice. Consumption reductions are allocated first, then solar generation uses the remaining grid import.")
    st.markdown("#### How did impact change through the year?")
    field = st.radio("Show monthly", list(METRICS), format_func=lambda k:METRICS[k][0], horizontal=True, key="impact_metric")
    label, unit = METRICS[field]
    monthly = primary_rows(artifact(m, "financial_environmental", "asset_monthly.csv"), scope)
    site = primary_rows(artifact(m, "financial_environmental", "site_monthly.csv"), scope).sort_values("month")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72,.28], vertical_spacing=.1)
    for t, name in NAMES.items():
        part = monthly.loc[monthly.target.eq(t)].sort_values("month")
        fig.add_bar(x=part.month, y=part[field], name=name, marker_color=COLORS[t], marker_line_color=STEEL, marker_line_width=.8, row=1,col=1)
    fig.add_scatter(x=site.month, y=site.coverage*100, mode="lines+markers", name="Data coverage", line=dict(color=NEUTRAL), row=2,col=1)
    fig.update_layout(barmode="relative")
    style(fig, 500)
    fig.update_yaxes(title_text=unit, row=1,col=1)
    fig.update_yaxes(title_text="Coverage (%)", range=[0,105], row=2,col=1)
    show(fig)
    st.caption("Bars show the estimated impact; the lower line shows usable time coverage. Missing periods are not extrapolated.")
    limited = site.loc[site.coverage.lt(.5)]
    if not limited.empty:
        months = ", ".join(f"{pd.Timestamp(r.month).strftime('%B')} ({pct(r.coverage)})" for r in limited.itertuples())
        st.warning(f"Limited usable data: {months}. Lower recorded impact in these months does not mean better energy performance.")
    with st.expander("How sensitive are the estimates?"):
        scenarios = artifact(m, "evaluation", "electrical_scenarios.csv").copy()
        labels = {scope:"Main estimate · all four systems", "all_electrical_reduced":"Reduced residual estimate",
                  "without_ventilation":"Excluding ventilation", "all_feeders_pv_matched":"Consumption only · matched intervals"}
        scenarios["assumption"] = scenarios.scenario.map(labels).fillna(scenarios.scenario)
        table(scenarios, {"assumption":"Scenario", "capped_kwh":"Potential reduction (kWh)", "cost_eur":"Cost exposure (€)", "carbon_kg":"CO₂ (kg)"},
              {"Potential reduction (kWh)":"%,.2f", "Cost exposure (€)":"%,.2f", "CO₂ (kg)":"%,.2f"})
        st.caption("Alternative assumptions on the same eligible intervals, not statistical confidence limits. The main result always includes all four systems.")
    st.info("These estimates are conditional potential impacts, not verified energy savings, electricity bill savings, or marginal avoided emissions. The cost uses wholesale prices and the carbon estimate uses the supplied average grid-associated factors.")


def evaluation(m, summary):
    section("How well does the system work?", "The historical records do not contain confirmed equipment fault labels. To measure detection performance, known synthetic anomalies were injected and compared with the detector outputs.")
    phase = st.radio("Evaluation period", ["retrospective", "development"],
                     format_func=lambda x: {"retrospective":f"{summary['year']} — Performance evaluation", "development":"2022 — Model development"}[x], horizontal=True, key="eval_phase")
    filename = "classification_selected.csv" if phase == "retrospective" else "classification_development.csv"
    selected = ordered(artifact(m, "evaluation", filename)).reset_index(drop=True)
    overall = artifact(m, "evaluation", "classification_overall.csv").set_index("phase").loc[phase]
    metric_cards([("Accuracy", pct(overall.accuracy,2)), ("Precision", pct(overall.precision,2)),
                  ("Recall", pct(overall.recall,2)), ("F1-score", pct(overall.f1,2))])
    n = overall.TN + overall.FP + overall.FN + overall.TP
    st.caption(f"Selected detectors · {num(n,0)} evaluated synthetic intervals pooled across the four systems. These scores are not real-world fault detection accuracy. The 2023 evaluation uses historical data, not a future deployment test.")
    st.write(f"**How many abnormal readings did we find?** {pct(overall.recall,2)} of injected abnormal intervals were detected. Accuracy also includes normal readings, so it is not the same as the anomaly detection rate.")
    valid = selected.dropna(subset=["recall", "f1"])
    if not valid.empty:
        best = valid.loc[valid.f1.idxmax()]
        worst = valid.loc[valid.recall.idxmin()]
        st.write(f"{best.system} has the highest F1-score ({pct(best.f1,2)}). {worst.system} has the lowest recall ({pct(worst.recall,2)}): {num(worst.FN,0)} injected abnormal intervals were missed.")
    st.markdown("#### Detection performance by system")
    fig = go.Figure()
    for field, label, color in [("accuracy","Accuracy",STEEL), ("precision","Precision",ICE), ("recall","Recall",PEACH), ("f1","F1-score",NAVY)]:
        fig.add_bar(x=selected.system, y=selected[field]*100, name=label, marker_color=color, marker_line_color=STEEL, marker_line_width=.8,
                    hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0,105])
    show(style(fig, 365, "Score (%)"))
    table(selected, {"system":"System", "detector":"Detector", "accuracy":"Accuracy", "precision":"Precision", "recall":"Recall", "f1":"F1-score"},
          {field:"percent2" for field in ["Accuracy","Precision","Recall","F1-score"]})
    with st.expander("What do the scores mean?"):
        st.write("**Accuracy:** share of all evaluated readings classified correctly. **Precision:** share of predicted anomalies that were injected anomalies. **Recall:** share of injected anomalies that were detected. **F1-score:** balance between precision and recall.")
        st.write("Accuracy alone can be misleading when normal readings are much more common than anomalies.")
    st.markdown("#### Which readings were detected or missed?")
    show(confusion_plot(selected))
    st.caption("Blue = correct decisions; very light blue = mistakes. Colors represent decision type, not count. Counts refer to synthetic evaluation intervals.")
    metric_cards([("Correct normal", num(overall.TN,0)), ("False alarms", num(overall.FP,0)),
                  ("Missed anomalies", num(overall.FN,0)), ("Correct anomalies", num(overall.TP,0))])
    st.markdown("#### When can each system be evaluated?")
    coverage = ordered(artifact(m, "evaluation", "pipeline_coverage.csv"))
    fig = go.Figure()
    for field,label,color in [("measurement","Usable measurement",STEEL),("reference","Reference",ICE),
                              ("monitoring","Active detection",PEACH),("accounting","Impact eligible",NAVY)]:
        fig.add_bar(x=coverage.system, y=100*coverage[field], name=label, marker_color=color, marker_line_color=STEEL, marker_line_width=.8)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0,105])
    show(style(fig, 340, "Annual coverage (%)"))
    st.caption(f"Historical {summary['year']} coverage is independent of the synthetic evaluation period selected above. Low-light PV periods are intentionally excluded from active detection.")
    st.write(f"These bars show coverage for individual systems. The {pct(summary['coverage'])} on Overview is shared site-wide impact coverage, which requires all four systems and the grid meter.")
    with st.expander("What does each coverage measure mean?"):
        st.write("**Usable measurement:** valid measured power. **Reference:** usable measurement with an available expected value. **Active detection:** intervals where the detector can operate, including suitable light for PV. **Impact eligible:** intervals meeting individual-system accounting rules; this is not the same as active detection or shared site coverage.")
    with st.expander("Important limitations and methodology"):
        st.write("The evaluation uses synthetic faults because confirmed historical fault labels are unavailable. The solar reference relies on delayed measured weather, and performance on unseen years has not been established. Impact estimates depend on the quality of the reference and supplied price and carbon factors.")
        checks = artifact(m, "evaluation", "verification.csv")
        st.markdown("**Saved application verification checks**")
        table(checks, {"check":"Check", "passed":"Result"}, {"Result":lambda x:"Passed" if str(x).lower()=="true" else "Not passed"})
        st.caption("These are saved pipeline checks, not tests executed by the dashboard.")


# ---------------------------- App entry point ------------------------------

def main():
    st.sidebar.title("Honda Office Building")
    st.sidebar.caption("Sustainable energy management · Historical study")
    page = st.sidebar.radio("Explore the results", ["Overview", "Forecasting", "Anomalies", "Impact", "Evaluation"], label_visibility="collapsed")
    try:
        manifests = load_manifests()
        summary = artifact(manifests, "evaluation", "evaluation_summary.json")
        if summary["scenario"] != manifests["financial_environmental"].get("primary_scenario"):
            raise ValueError("Evaluation summary and impact receipt use different scenarios.")
        if set(summary["assets"]) != set(NAMES):
            raise ValueError("The main evaluation does not include all four systems.")
        stamp = pd.Timestamp(manifests["evaluation"]["created_utc"])
        st.sidebar.divider()
        st.sidebar.markdown(f"**Analysis year:** {int(summary['year'])}")
        st.sidebar.caption(f"Application results generated {stamp.strftime('%d %b %Y, %H:%M')} UTC")
        st.sidebar.caption("Read-only · saved application results")
        if page == "Overview":
            st.markdown('''<div class="hero"><div class="eyebrow">HONDA OFFICE BUILDING · HISTORICAL ENERGY STUDY</div>
            <h1>Sustainable Building Energy Management</h1><p>Explore electricity use and solar generation, identify unusual behaviour and estimate its potential financial and environmental impact.</p></div>''', unsafe_allow_html=True)
        else:
            st.markdown('''<div class="hero compact"><div class="eyebrow">HONDA OFFICE BUILDING · HISTORICAL ENERGY STUDY</div>
            <h1>Sustainable Building Energy Management</h1></div>''', unsafe_allow_html=True)

        pages = {"Overview":overview,"Forecasting":forecasting,"Anomalies":anomalies,"Impact":impact,"Evaluation":evaluation}
        pages[page](manifests, summary)
        st.divider()
        st.caption("Data source: [Honda R&D Europe dataset (Dryad)](https://doi.org/10.5061/dryad.73n5tb363). Results: completed application artifacts · 15-minute measurements · No live monitoring or automatic model retraining.")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        st.error("The dashboard cannot load a consistent set of application results.")
        st.write("Complete the application pipeline from the project root, then reload this page. Do not copy notebook outputs into the application directory.")
        st.code("python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage all", language="bash")
        st.caption(f"Details: {error}")


if __name__ == "__main__":
    main()
