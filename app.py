"""
Tokyo Electricity Demand Predictor - Streamlit app.

Pick a day and the weather; the trained Gradient Boosting model predicts the electricity demand in the
Tokyo (TEPCO) area for every hour of that day, shows how sure it is, and compares it with what really
happened and with the power supply TEPCO had prepared.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from predictor import FIRST_DAY, LAST_DAY, LIMITS, DemandPredictor, InputError, Weather

st.set_page_config(page_title="Tokyo Electricity Demand Predictor", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")

EXAMPLES = [("Hottest day of 2026", date(2026, 7, 23)), ("Cold winter workday", date(2026, 1, 23)),
            ("Golden Week holiday", date(2026, 5, 4)), ("Latest day in the data", date(2026, 10, 12))]
PRED, ACTUAL, SUPPLY = "#ff6a4d", "#8fb8de", "#7d8b99"
LEVEL_COLOR = {"good": "#3ecf8e", "warning": "#f5b83d", "critical": "#ff5a5a"}

st.markdown("""
<style>
.block-container {padding-top: 3.4rem; max-width: 1320px;}
.app-bar {background: #0e3a5c; color: #f2f7fb; border-radius: 16px; padding: 16px 22px; display: flex;
          align-items: center; gap: 14px; margin-bottom: 14px;}
.app-bar h1 {font-size: 27px; margin: 0; padding: 0; color: #f2f7fb; line-height: 1.15;}
.app-bar p {margin: 4px 0 0; color: #a9c4da; font-size: 15px;}
.pill {margin-left: auto; font-size: 13px; color: #a9c4da; border: 1px solid #2b5a80; border-radius: 999px;
       padding: 3px 10px; white-space: nowrap;}
.logo {flex: none;}
.day-line {font-size: 21px; font-weight: 600; margin: 2px 0 2px;}
.chip {display: inline-block; font-size: 13px; border-radius: 999px; padding: 2px 10px; margin-right: 6px;
       background: rgba(143,184,222,.14); color: #cfe0ef;}
.chip.test {background: rgba(62,207,142,.15); color: #7fe3b4;}
.chip.train {background: rgba(245,184,61,.15); color: #f5cf7d;}
.card {border: 1px solid rgba(143,184,222,.18); border-radius: 14px; padding: 14px 16px; background: #13222f;
       height: 100%;}
.card .label {font-size: 13px; color: #9fb0c0; margin-bottom: 4px;}
.card .value {font-size: 28px; font-weight: 700; line-height: 1.1; color: #f2f7fb;}
.card .value small {font-size: 15px; font-weight: 500; color: #9fb0c0;}
.card .sub {font-size: 13px; color: #9fb0c0; margin-top: 6px;}
.dot {display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px;}
.step {font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #9fb0c0; margin: 6px 0 2px;}
@media (max-width: 640px) {.app-bar {flex-wrap: wrap;} .pill {margin-left: 0;} .app-bar h1 {font-size: 22px;}}
</style>
""", unsafe_allow_html=True)

LOGO = ('<svg class="logo" width="44" height="44" viewBox="0 0 34 34"><circle cx="17" cy="17" r="16" fill="#e8452c"/>'
        '<path d="M19 5 9 19h7l-2 10 11-15h-7z" fill="#fff"/></svg>')


@st.cache_resource(show_spinner="Loading the trained model…")
def get_predictor() -> DemandPredictor:
    return DemandPredictor()


try:
    P = get_predictor()
except Exception as e:                                       # noqa: BLE001 - show any start-up problem clearly
    st.error(f"The app could not start: {e}")
    st.stop()


# ------------------------------------------------------------------ state
def set_day(day: date):
    w = P.actual_weather(day)
    st.session_state.update(day=day, max_temp=w.max_temp, min_temp=w.min_temp, humidity=int(w.humidity),
                            sunshine=w.sunshine)


def on_date_change():
    set_day(st.session_state.day)


def shift_temp(delta: float):
    lo, hi = LIMITS["min_temp"][0], LIMITS["max_temp"][1]
    st.session_state.max_temp = round(min(hi, st.session_state.max_temp + delta), 1)
    st.session_state.min_temp = round(max(lo, min(LIMITS["min_temp"][1], st.session_state.min_temp + delta)), 1)


if "day" not in st.session_state:
    set_day(EXAMPLES[0][1])

# ------------------------------------------------------------------ header
status = (f"<span class='dot' style='background:#3ecf8e'></span>Model ready · test error {P.test_mape:.2f} %"
          if P.model_ok else "<span class='dot' style='background:#f5b83d'></span>Model loaded · check failed")
st.markdown(f"<div class='app-bar'>{LOGO}<div><h1>Tokyo Electricity Demand Predictor</h1>"
            "<p>Pick a day, set the weather, and the trained model predicts demand for every hour.</p></div>"
            f"<span class='pill'>{status}</span></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ inputs (left column)
left, right = st.columns([1, 2.75], gap="large")
with left, st.container(border=True):
    st.markdown("<div class='step'>Step 1</div>", unsafe_allow_html=True)
    st.markdown("### Pick a day")
    st.date_input("Day", min_value=FIRST_DAY, max_value=LAST_DAY, key="day", on_change=on_date_change,
                  format="YYYY-MM-DD", help=f"Any day from {FIRST_DAY:%d %b %Y} to {LAST_DAY:%d %b %Y}.")
    st.caption("Or try an example:")
    for i, (label, d) in enumerate(EXAMPLES):
        st.button(f"{label} · {d:%d %b}", key=f"ex{i}", on_click=set_day, args=(d,), width="stretch")

    st.markdown("<div class='step'>Step 2</div>", unsafe_allow_html=True)
    st.markdown("### Set the weather")
    st.caption("It starts with the real weather of that day. Change it to ask “what if?”.")
    c1, c2 = st.columns(2)
    c1.number_input("Max temp (°C)", min_value=LIMITS["max_temp"][0], max_value=LIMITS["max_temp"][1], step=0.5,
                    key="max_temp", format="%.1f", help="Highest temperature in Tokyo that day.")
    c2.number_input("Min temp (°C)", min_value=LIMITS["min_temp"][0], max_value=LIMITS["min_temp"][1], step=0.5,
                    key="min_temp", format="%.1f", help="Lowest temperature in Tokyo that day.")
    st.slider("Humidity (%)", 0, 100, key="humidity", help="Average relative humidity in Tokyo.")
    st.slider("Sunshine (hours)", 0.0, 14.0, step=0.1, key="sunshine", format="%.1f",
              help="Hours of sunshine in the Kanto region. Sun lowers demand: rooftop solar covers part of it.")
    b1, b2, b3 = st.columns(3)
    b1.button("−3 °C", on_click=shift_temp, args=(-3,), width="stretch", help="Make the whole day 3 °C colder.")
    b2.button("+3 °C", on_click=shift_temp, args=(3,), width="stretch", help="Make the whole day 3 °C hotter.")
    b3.button("Reset", on_click=set_day, args=(st.session_state.day,), width="stretch",
              help="Back to the real weather of this day.")


with right:
    # ------------------------------------------------------------------ run the model
    weather = Weather(max_temp=float(st.session_state.max_temp), min_temp=float(st.session_state.min_temp),
                      humidity=float(st.session_state.humidity), sunshine=float(st.session_state.sunshine))
    try:
        r = P.predict(st.session_state.day, weather)
    except InputError as e:
        st.error(f"**Please check your input.** {e}")
        st.stop()
    except Exception as e:                                       # noqa: BLE001
        st.error(f"Something went wrong while predicting: {e}")
        st.stop()

    info = P.day_info(r.day)
    chip = ("<span class='chip train'>Seen in training (2022–2025)</span>" if r.seen_in_training
            else "<span class='chip test'>Unseen test day (2026)</span>")
    st.markdown(f"<div class='day-line'>{r.day:%A, %d %B %Y}</div><span class='chip'>{info['kind']}</span>"
                f"<span class='chip'>{info['season']}</span>{chip}", unsafe_allow_html=True)
    st.write("")

    if r.scenario:
        a = r.actual_weather
        st.info(f"**What-if scenario.** Your weather: {weather.max_temp:g} / {weather.min_temp:g} °C, "
                f"{weather.humidity:g} % humidity, {weather.sunshine:g} h sun. The real weather was "
                f"{a.max_temp:g} / {a.min_temp:g} °C, {a.humidity:g} %, {a.sunshine:g} h. " + " ".join(r.notes),
                icon="🧪")
    for w in r.warnings:
        st.warning(w, icon="⚠️")
    if r.seen_in_training and not r.scenario:
        st.caption("This day was used to train the model, so the match with reality looks better than it really is. "
                   "Pick a 2026 day to see true test performance.")

    # ------------------------------------------------------------------ result cards
    if r.scenario:
        peak_sub = f"at {r.peak_hour:02d}:00 · {r.peak_gw - r.base_peak_gw:+.1f} GW from your weather"
        energy_sub = f"{r.energy_gwh - r.base_energy_gwh:+,.0f} GWh from your weather"
    else:
        peak_sub = f"at {r.peak_hour:02d}:00 · real peak {r.actual_peak_gw:.1f} GW at {r.actual_peak_hour:02d}:00"
        energy_sub = f"real: {r.hourly['actual'].sum():,.0f} GWh"
    cards = [
        ("Predicted peak", f"{r.peak_gw:.1f} <small>GW</small>", peak_sub),
        ("Lowest hour", f"{r.min_gw:.1f} <small>GW</small>", f"at {int(r.hourly['predicted'].argmin()):02d}:00"),
        ("Energy for the day", f"{r.energy_gwh:,.0f} <small>GWh</small>", energy_sub),
        ("Grid status at peak",
         f"<span style='color:{LEVEL_COLOR[r.grid_level]}'>{r.grid_status}</span>",
         f"{r.peak_usage_pct:.0f} % of the supply TEPCO prepared"),
    ]
    for col, (label, value, sub) in zip(st.columns(4), cards):
        col.markdown(f"<div class='card'><div class='label'>{label}</div><div class='value'>{value}</div>"
                     f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
    st.write("")

    # ------------------------------------------------------------------ chart
    h = r.hourly.copy()
    h["time"] = h["hour"].map(lambda x: f"{x:02d}:00")
    pred_name = "Predicted (your weather)" if r.scenario else "Predicted"
    lines = pd.concat([
        pd.DataFrame({"hour": h["hour"], "time": h["time"], "GW": h["predicted"], "series": pred_name}),
        pd.DataFrame({"hour": h["hour"], "time": h["time"], "GW": h["actual"], "series": "Actual (real weather)"}),
        pd.DataFrame({"hour": h["hour"], "time": h["time"], "GW": h["supply"], "series": "Supply prepared by TEPCO"}),
    ])
    color = alt.Color("series:N", title=None, scale=alt.Scale(domain=[pred_name, "Actual (real weather)",
                                                                   "Supply prepared by TEPCO"],
                                                           range=[PRED, ACTUAL, SUPPLY]),
                      legend=alt.Legend(orient="top", labelColor="#cfe0ef", labelFontSize=13, symbolType="stroke", symbolStrokeWidth=3))
    x = alt.X("hour:Q", title="Hour of day", scale=alt.Scale(domain=[0, 23], nice=False),
              axis=alt.Axis(values=list(range(0, 24, 3)), labelExpr="(datum.value < 10 ? '0' : '') + datum.value + ':00'"))
    band = alt.Chart(h).mark_area(color=PRED, opacity=0.16).encode(
        x=x, y=alt.Y("low:Q", title="Electricity demand (GW)", scale=alt.Scale(zero=False)), y2="high:Q",
        tooltip=[alt.Tooltip("time:N", title="Hour"), alt.Tooltip("low:Q", title="Likely from (GW)", format=".1f"),
                 alt.Tooltip("high:Q", title="Likely to (GW)", format=".1f")])
    line = alt.Chart(lines).mark_line(strokeWidth=2.5).encode(
        x=x, y="GW:Q", color=color,
        strokeDash=alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
            domain=[pred_name, "Actual (real weather)", "Supply prepared by TEPCO"], range=[[1, 0], [6, 4], [2, 3]])),
        tooltip=[alt.Tooltip("time:N", title="Hour"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("GW:Q", format=".2f")])
    hover = alt.Chart(lines).mark_circle(size=140, opacity=0).encode(
        x=x, y="GW:Q", tooltip=[alt.Tooltip("time:N", title="Hour"), alt.Tooltip("series:N", title="Series"),
                                alt.Tooltip("GW:Q", format=".2f")])
    chart = (band + line + hover).properties(height=380).configure(background="transparent").configure_axis(
        labelColor="#9fb0c0", titleColor="#9fb0c0", gridColor="#22313f", domainColor="#2b3b4a", tickColor="#2b3b4a",
        labelFontSize=12, titleFontSize=13).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")
    st.caption("The shaded band is where the real demand fell 80 % of the time in the 2026 test, for each hour.")

    if r.error_pct is not None:
        good = r.error_pct <= 3
        msg = (f"Average error on this day: **{r.error_pct:.1f} %**. "
               + ("That is within the 3 % that grid planners consider a good day-ahead forecast."
                  if good else "That is a harder day than usual for the model."))
        (st.success if good else st.warning)(msg, icon="✅" if good else "⚠️")

    # ------------------------------------------------------------------ details
    tab1, tab2, tab3 = st.tabs(["Hourly table", "How it works", "Model check"])
    with tab1:
        table = pd.DataFrame({"Hour": h["time"], "Tokyo °C": h["temp_tokyo"].round(1),
                              "Predicted GW": h["predicted"].round(2), "Likely range GW":
                              h["low"].round(1).astype(str) + " – " + h["high"].round(1).astype(str),
                              "Actual GW": h["actual"].round(2), "Supply GW": h["supply"].round(2),
                              "Usage %": h["usage_pct"].round(0).astype(int)})
        st.dataframe(table, hide_index=True, width="stretch", height=420)
        st.download_button("Download as CSV", table.to_csv(index=False).encode(), f"prediction_{r.day}.csv",
                           "text/csv")
    with tab2:
        st.markdown(f"""
    1. **Your input:** a day and its weather (max and min temperature, humidity, sunshine).
    2. **Processing:** the app builds the 30 features the model was trained on: the hour, the day of the week,
       holidays and bridge days, the temperature for every hour (the real daily shape, stretched to your min and max),
       heating and cooling degrees, humidity, sunshine, and the demand from 2 days and 1 week earlier.
    3. **The model:** a tuned Gradient Boosting model (scikit-learn `HistGradientBoostingRegressor`) trained on
       April 2022 – December 2025. It predicts the demand for all 24 hours.
    4. **The result:** the hourly curve with an 80 % band, the peak, the energy for the day, and the grid status,
       using TEPCO's bands: stable below 92 % of supply, tight 92–97 %, very tight from 97 %.

    Valid days: **{FIRST_DAY:%d %b %Y} – {LAST_DAY:%d %b %Y}**. The model needs the demand from the week before the day.
    """)
    with tab3:
        st.markdown(f"""
    Every time the app starts, it re-runs the model on all **6,840 hours of the 2026 test period** (never seen in
    training) to check that the model loaded correctly.

    | Check | Result |
    |---|---|
    | Model loaded from | {P.backend} |
    | Test error (MAPE) | **{P.test_mape:.2f} %** (expected 2.02 %) |
    | Hours predicted within 3 % | {P.test_within3:.0f} % |
    | Status | {"✅ passed" if P.model_ok else "⚠️ different from expected"} |
    """)

st.caption("Data © TEPCO Power Grid and the Japan Meteorological Agency (processed), via kaseee/tokyo-grid-lab. "
           "Model: tuned Gradient Boosting (scikit-learn), 30 features, trained on Apr 2022 – Dec 2025.")
