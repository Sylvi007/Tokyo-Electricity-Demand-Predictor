"""
Tests for the Tokyo Electricity Demand Predictor.   Run:  python -m pytest -q

They check that the model loads and still has its known accuracy, that predictions are sensible, that bad
input is rejected with a clear message, that the web version gives the same numbers, and that the
Streamlit app runs.
"""
import json
import random
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from predictor import (FEATURES, FIRST_DAY, LAST_DAY, TREES_FILE, DemandPredictor, InputError, TreeModel, Weather)


@pytest.fixture(scope="module")
def P():
    return DemandPredictor()


# ---------------------------------------------------------------- model
def test_model_loads_and_passes_self_check(P):
    assert P.backend.startswith("scikit-learn")
    assert P.model_ok
    assert P.test_mape == pytest.approx(2.017, abs=0.01)


def test_fallback_trees_give_identical_predictions(P):
    test = P.data[P.data.index >= "2026-01-01"][FEATURES]
    assert np.abs(P.model.predict(test) - TreeModel(TREES_FILE).predict(test)).max() < 1e-9


def test_weather_code_rebuilds_the_training_features(P):
    """With the real weather, the what-if code must produce the same features the model was trained on."""
    for day in ["2022-04-08", "2023-01-15", "2024-08-05", "2026-05-04", "2026-10-12"]:
        d = P.parse_day(day)
        a = P.actual_weather(d)
        exact = Weather(*(float(v) for v in P._day_rows(d)[["temp_tokyo_c"]].agg(["max", "min"]).iloc[:, 0]),
                        humidity=a.humidity, sunshine=a.sunshine)
        rebuilt = P._apply_weather(d, exact, replace(a, max_temp=a.max_temp + 1))[FEATURES].to_numpy()
        assert np.abs(rebuilt - P._day_rows(d)[FEATURES].to_numpy()).max() < 1e-9


# ---------------------------------------------------------------- predictions
def test_prediction_is_complete_and_sensible(P):
    r = P.predict("2026-07-23")
    h = r.hourly
    assert len(h) == 24 and list(h["hour"]) == list(range(24))
    assert (h["predicted"] > 10).all() and (h["predicted"] < 80).all()
    assert (h["low"] <= h["predicted"]).all() and (h["predicted"] <= h["high"]).all()
    assert r.energy_gwh == pytest.approx(h["predicted"].sum())
    assert r.error_pct < 3                          # an unseen 2026 test day
    assert not r.scenario and not r.seen_in_training
    assert r.grid_status in {"Stable", "Tight", "Very tight"}


@pytest.mark.parametrize("day, delta, more", [("2026-07-16", +3, True), ("2026-01-23", -3, True),
                                              ("2026-07-16", -3, False)])
def test_weather_changes_move_demand_the_right_way(P, day, delta, more):
    a = P.actual_weather(day)
    r = P.predict(day, replace(a, max_temp=a.max_temp + delta, min_temp=a.min_temp + delta))
    assert r.scenario
    assert (r.energy_gwh > r.base_energy_gwh) == more


def test_training_days_are_flagged(P):
    assert P.predict("2025-08-05").seen_in_training
    assert not P.predict("2026-08-05").seen_in_training


def test_extreme_weather_gives_a_warning(P):
    r = P.predict("2026-01-23", Weather(max_temp=30, min_temp=20, humidity=60, sunshine=5))
    assert any("outside what the model has seen" in w for w in r.warnings)


# ---------------------------------------------------------------- input validation
@pytest.mark.parametrize("day, message", [("", "choose a date"), ("abc", "not a valid date"),
                                          ("2026-02-30", "not a valid date"), ("2020-01-01", "between"),
                                          ("2026-10-13", "between"), (None, "choose a date")])
def test_bad_dates_are_rejected(P, day, message):
    with pytest.raises(InputError, match=message):
        P.predict(day)


@pytest.mark.parametrize("weather, message", [
    (Weather(30, 35, 60, 5), "lower than the minimum"), (Weather(60, 20, 60, 5), "between -15 and 45"),
    (Weather(30, 20, 120, 5), "Humidity must be between"), (Weather(30, 20, 60, -1), "Sunshine must be between"),
    (Weather(float("nan"), 20, 60, 5), "must be a number"), (Weather("hot", 20, 60, 5), "must be a number")])
def test_bad_weather_is_rejected(P, weather, message):
    with pytest.raises(InputError, match=message):
        P.predict("2026-08-05", weather)


# ---------------------------------------------------------------- web version
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_web_engine_gives_the_same_predictions(P, tmp_path):
    rng = random.Random(7)
    days = pd.date_range(FIRST_DAY, LAST_DAY).strftime("%Y-%m-%d").tolist()
    cases = []
    for day in rng.sample(days, 120):
        r = P.predict(day)
        cases.append({"day": day, "weather": None, "predicted": r.hourly["predicted"].tolist(),
                      "grid_status": r.grid_status, "warnings": len(r.warnings)})
    for day in rng.sample(days, 120):
        a = P.actual_weather(day)
        mx = round(a.max_temp + rng.uniform(-6, 6), 1)
        w = Weather(mx, round(mx - rng.uniform(2, 12), 1), rng.randint(20, 100), round(rng.uniform(0, 12), 1))
        r = P.predict(day, w)
        cases.append({"day": day, "weather": w.as_dict(), "predicted": r.hourly["predicted"].tolist(),
                      "grid_status": r.grid_status, "warnings": len(r.warnings)})
    for day, w in [("", None), ("2020-05-01", None), ("2026-08-05", Weather(30, 35, 60, 5))]:
        with pytest.raises(InputError) as e:
            P.predict(day, w)
        cases.append({"day": day, "weather": w.as_dict() if w else None, "error": str(e.value)})
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases))
    out = subprocess.run(["node", "parity.js", str(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


# ---------------------------------------------------------------- Streamlit app
def test_streamlit_app_runs_and_reports_bad_input():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    assert any("Average error on this day" in s.value for s in at.success)

    at.number_input(key="min_temp").set_value(39.0).run()           # min above max
    assert any("lower than the minimum" in e.value for e in at.error)

    at.button(key="ex2").click().run()                              # an example day resets the weather
    assert not at.error and at.session_state.day.isoformat() == "2026-05-04"
