"""
Prediction core of the Tokyo Electricity Demand Predictor.

It loads the trained model (tuned Gradient Boosting from the Model-Improvement project) and the hourly
TEPCO + JMA dataset, builds the model's 30 features for any day the user picks, applies the user's
weather, runs the model and returns a 24-hour prediction with an uncertainty band and a grid status.

Used by app.py (Streamlit) and test_predictor.py. The web version (engine.js) is a port of this file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "final_model.joblib"
TREES_FILE = HERE / "model_trees.json"
DATA_FILE = HERE / "tokyo_hourly_clean.csv.gz"

FEATURES = [
    "temp_tokyo_c", "temp_kanto_c", "temp_kanto_24h_mean_c", "temp_kanto_max_today_c", "cooling_degrees",
    "heating_degrees", "rh_tokyo_pct", "sun_kanto_h", "hour_sin", "hour_cos", "doy_sin", "doy_cos", "hour",
    "dayofweek", "month", "is_workday", "is_holiday", "bridge_day", "prev_day_off", "next_day_off",
    "off_run_length", "holiday_period", "temp_kanto_min_today_c", "temp_kanto_3h_ago_c", "heating_degrees_24h",
    "cooling_degrees_24h", "demand_lag48h", "demand_lag168h", "demand_d2_mean", "demand_d2_max",
]

FIRST_DAY = date(2022, 4, 8)      # the first day with a full week of demand history before it
LAST_DAY = date(2026, 10, 12)     # the last day in the data
TEST_START = date(2026, 1, 1)     # days from here on were never seen during training
EXPECTED_TEST_MAPE = 2.02         # from the Model-Improvement project; checked again at start-up

# Hard limits: anything outside is rejected. Values inside but unusual for the month only give a warning.
LIMITS = {"max_temp": (-15.0, 45.0), "min_temp": (-20.0, 40.0), "humidity": (0.0, 100.0), "sunshine": (0.0, 14.0)}
# TEPCO "でんき予報" usage-rate bands: stable < 92 %, tight 92-97 %, very tight >= 97 %
RECORD_GW = 59.3                  # highest hourly demand in the training data (2 Aug 2022)
GRID_BANDS = [(92.0, "Stable", "good"), (97.0, "Tight", "warning"), (float("inf"), "Very tight", "critical")]


def _seqsum(values) -> float:
    total = 0.0
    for v in values:
        total += float(v)
    return total


class InputError(ValueError):
    """Raised when the user's input cannot be used. The message is shown to the user as it is."""


@dataclass
class Weather:
    max_temp: float      # Tokyo, °C
    min_temp: float      # Tokyo, °C
    humidity: float      # Tokyo daily mean, %
    sunshine: float      # Kanto, hours of sunshine in the day

    def as_dict(self) -> dict:
        return {"max_temp": self.max_temp, "min_temp": self.min_temp, "humidity": self.humidity,
                "sunshine": self.sunshine}


@dataclass
class Prediction:
    day: date
    weather: Weather
    actual_weather: Weather
    scenario: bool                     # True when the user changed the weather
    seen_in_training: bool             # days before 2026 were used to train the model
    hourly: pd.DataFrame               # hour, predicted, low, high, actual, supply, usage_pct
    peak_gw: float
    peak_hour: int
    min_gw: float
    energy_gwh: float
    peak_usage_pct: float
    grid_status: str
    grid_level: str
    actual_peak_gw: float
    actual_peak_hour: int
    error_pct: float | None            # mean absolute % error vs. reality (only when the weather is real)
    base_peak_gw: float                # prediction with the real weather, to show the effect of a scenario
    base_energy_gwh: float
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Features (same code as the training project, so the model sees exactly what it was trained on)
# --------------------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dayofweek"] = out.index.dayofweek
    out["is_workday"] = out["is_workday"].astype(int)
    out["is_holiday"] = out["is_holiday"].astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    doy = out.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["rh_tokyo_pct"] = out["rh_tokyo_pct"].fillna(out.groupby("hour")["rh_tokyo_pct"].transform(
        lambda s: s.interpolate(limit_direction="both")))
    out = add_weather_features(out)

    day = out.index.normalize()
    daily = pd.Series(out["is_workday"].groupby(day).first().astype(int))
    off = 1 - daily
    prev_off, next_off = off.shift(1, fill_value=0), off.shift(-1, fill_value=0)
    run_len = off.groupby((off != off.shift()).cumsum()).transform("sum") * off
    md = daily.index.month * 100 + daily.index.day
    period = np.select([(md >= 429) & (md <= 506), (md >= 810) & (md <= 818), (md >= 1227) | (md <= 104)],
                       [1, 2, 3], 0)                                  # Golden Week, Obon, New Year
    cal = pd.DataFrame({"bridge_day": ((daily == 1) & (prev_off == 1) & (next_off == 1)).astype(int),
                        "prev_day_off": prev_off, "next_day_off": next_off, "off_run_length": run_len,
                        "holiday_period": period}, index=daily.index)
    for c in cal:
        out[c] = cal[c].reindex(day).to_numpy()

    out["demand_lag48h"] = out["demand_gw"].shift(48)
    out["demand_lag168h"] = out["demand_gw"].shift(168)
    d = out["demand_gw"].groupby(day)
    out["demand_d2_mean"] = d.mean().shift(2).reindex(day).to_numpy()
    out["demand_d2_max"] = d.max().shift(2).reindex(day).to_numpy()
    return out


def add_weather_features(out: pd.DataFrame) -> pd.DataFrame:
    """Every feature that depends on the weather. Re-run when the user changes the weather."""
    day = out.index.normalize()
    out["temp_kanto_24h_mean_c"] = out["temp_kanto_c"].rolling(24, min_periods=1).mean()
    out["cooling_degrees"] = (out["temp_kanto_c"] - 22).clip(lower=0)
    out["heating_degrees"] = (16 - out["temp_kanto_c"]).clip(lower=0)
    out["temp_kanto_max_today_c"] = out.groupby(day)["temp_kanto_c"].transform("max")
    out["temp_kanto_min_today_c"] = out.groupby(day)["temp_kanto_c"].transform("min")
    out["temp_kanto_3h_ago_c"] = out["temp_kanto_c"].shift(3).bfill()
    out["heating_degrees_24h"] = out["heating_degrees"].rolling(24, min_periods=1).mean()
    out["cooling_degrees_24h"] = out["cooling_degrees"].rolling(24, min_periods=1).mean()
    return out


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
class TreeModel:
    """Fallback: the same Gradient Boosting trees read from model_trees.json (exported by export_web.py).

    Used only if final_model.joblib cannot be opened, e.g. with a different scikit-learn version.
    It gives the same predictions (checked in test_predictor.py)."""

    def __init__(self, path: Path):
        spec = json.loads(path.read_text())
        self.baseline = spec["baseline"]
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in spec["trees"]]

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        total = np.full(len(X), self.baseline)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), dtype=int)
            while True:
                leaf = t["leaf"][node] == 1
                if leaf.all():
                    break
                x = X[rows, t["feature"][node]]
                go_left = np.where(np.isnan(x), t["missing_left"][node] == 1, x <= t["threshold"][node])
                node = np.where(leaf, node, np.where(go_left, t["left"][node], t["right"][node]))
            total += t["value"][node]
        return total


def load_model():
    """Returns (model, backend name). Raises RuntimeError with a readable message if nothing works."""
    problems = []
    try:
        import joblib
        bundle = joblib.load(MODEL_FILE)
        if list(bundle["features"]) != FEATURES:
            raise ValueError("the model expects different features")
        return bundle["model"], "scikit-learn (final_model.joblib)"
    except Exception as e:                                           # noqa: BLE001 - try the fallback
        problems.append(f"final_model.joblib: {e}")
    try:
        return TreeModel(TREES_FILE), "exported trees (model_trees.json)"
    except Exception as e:                                           # noqa: BLE001
        problems.append(f"model_trees.json: {e}")
    raise RuntimeError("The trained model could not be loaded. " + " | ".join(problems))


# --------------------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------------------
class DemandPredictor:
    def __init__(self):
        if not DATA_FILE.exists():
            raise RuntimeError(f"Data file {DATA_FILE.name} is missing.")
        raw = pd.read_csv(DATA_FILE, parse_dates=["datetime"], index_col="datetime").sort_index()
        self.data = build_features(raw)
        self.model, self.backend = load_model()

        # Start-up self-check: predict the whole 2026 test period and compare with the known accuracy.
        test = self.data[self.data.index >= pd.Timestamp(TEST_START)]
        pred = self.model.predict(test[FEATURES])
        rel = (test["demand_gw"].to_numpy() - pred) / pred
        self.test_mape = float(np.mean(np.abs(test["demand_gw"].to_numpy() - pred) / test["demand_gw"]) * 100)
        self.test_within3 = float(np.mean(np.abs(rel) <= 0.03) * 100)
        self.model_ok = abs(self.test_mape - EXPECTED_TEST_MAPE) < 0.05
        # Uncertainty band: the 10th-90th percentile of real errors in 2026, for each hour of the day
        hours = test["hour"].to_numpy()
        self.band = {h: (float(np.quantile(rel[hours == h], 0.10)), float(np.quantile(rel[hours == h], 0.90)))
                     for h in range(24)}

        days = self.data.index.normalize()
        t = self.data["temp_tokyo_c"]
        daily_max, daily_min = t.groupby(days).max(), t.groupby(days).min()
        self.month_range = {m: (float(daily_min[daily_min.index.month == m].min()),
                                float(daily_max[daily_max.index.month == m].max())) for m in range(1, 13)}
        sun = self.data.groupby([self.data.index.month, "hour"])["sun_kanto_h"].mean()
        self.sun_profile = {m: (sun.loc[m] / sun.loc[m].sum()).reindex(range(24)).fillna(0).to_numpy()
                            for m in range(1, 13)}

    # ---- inputs -----------------------------------------------------------------------
    @staticmethod
    def parse_day(value) -> date:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise InputError("Please choose a date.")
        try:
            day = pd.Timestamp(value).date()
        except (ValueError, TypeError):
            raise InputError(f"“{value}” is not a valid date. Use the format YYYY-MM-DD, e.g. 2026-08-05.") from None
        if not FIRST_DAY <= day <= LAST_DAY:
            raise InputError(f"Please choose a date between {FIRST_DAY:%d %b %Y} and {LAST_DAY:%d %b %Y}. "
                             "The model needs the demand from the week before, which only exists in that range.")
        return day

    def _day_rows(self, day: date) -> pd.DataFrame:
        start = pd.Timestamp(day)
        return self.data.loc[start: start + pd.Timedelta(hours=23)]

    def actual_weather(self, day) -> Weather:
        rows = self._day_rows(self.parse_day(day))
        return Weather(max_temp=round(float(rows["temp_tokyo_c"].max()), 1),
                       min_temp=round(float(rows["temp_tokyo_c"].min()), 1),
                       humidity=round(_seqsum(rows["rh_tokyo_pct"]) / 24),
                       sunshine=round(_seqsum(rows["sun_kanto_h"]), 1))

    def check_weather(self, day: date, w: Weather) -> list[str]:
        """Raises InputError for impossible values, returns warnings for unusual ones."""
        names = {"max_temp": "Maximum temperature", "min_temp": "Minimum temperature", "humidity": "Humidity",
                 "sunshine": "Sunshine"}
        units = {"max_temp": "°C", "min_temp": "°C", "humidity": "%", "sunshine": "hours"}
        for key, (lo, hi) in LIMITS.items():
            v = getattr(w, key)
            if v is None or not isinstance(v, (int, float)) or np.isnan(v):
                raise InputError(f"{names[key]} must be a number.")
            if not lo <= v <= hi:
                raise InputError(f"{names[key]} must be between {lo:g} and {hi:g} {units[key]} (you entered {v:g}).")
        if w.max_temp < w.min_temp:
            raise InputError(f"The maximum temperature ({w.max_temp:g} °C) is lower than the minimum "
                             f"({w.min_temp:g} °C). Please swap them.")
        warnings = []
        lo, hi = self.month_range[day.month]
        if w.max_temp > hi + 2 or w.min_temp < lo - 2:
            warnings.append(f"This weather is outside what the model has seen for {day:%B} "
                            f"({lo:.0f} to {hi:.0f} °C in Tokyo), so the prediction is less reliable. A tree-based "
                            "model cannot go beyond the demand levels it learned from, so extreme what-ifs level off.")
        if w.max_temp - w.min_temp > 20:
            warnings.append("A difference of more than 20 °C within one day is very unusual for Tokyo.")
        return warnings

    # ---- weather scenario ---------------------------------------------------------------
    def _apply_weather(self, day: date, w: Weather, actual: Weather) -> pd.DataFrame:
        """The day's feature rows with the user's weather. Uses plain left-to-right sums (not pandas) so that
        the web version, which does the same, gets exactly the same numbers."""
        start = pd.Timestamp(day)
        win = self.data.loc[start - pd.Timedelta(hours=24): start + pd.Timedelta(hours=23)]
        tt, tk = win["temp_tokyo_c"].to_numpy().copy(), win["temp_kanto_c"].to_numpy().copy()
        rh, sun = win["rh_tokyo_pct"].to_numpy().copy(), win["sun_kanto_h"].to_numpy().copy()
        if abs(w.max_temp - actual.max_temp) > 0.05 or abs(w.min_temp - actual.min_temp) > 0.05:
            t = tt[24:].copy()
            tmin, tmax = t.min(), t.max()
            if tmax - tmin < 0.1:
                new = t + (w.max_temp + w.min_temp) / 2 - (tmax + tmin) / 2
            else:   # keep the day's real shape, stretch it to the new min and max
                new = w.min_temp + (t - tmin) * (w.max_temp - w.min_temp) / (tmax - tmin)
            tt[24:] = new
            tk[24:] = tk[24:] + (new - t)
        if abs(w.humidity - actual.humidity) > 0.5:
            mean = _seqsum(rh[24:]) / 24
            rh[24:] = np.clip(rh[24:] + w.humidity - mean, 1, 100)
        if abs(w.sunshine - actual.sunshine) > 0.05:
            total = _seqsum(sun[24:])
            shape = sun[24:] / total if total > 0.05 else self.sun_profile[day.month]
            sun[24:] = np.clip(shape * w.sunshine, 0, 1)

        cool, heat = np.maximum(tk - 22, 0), np.maximum(16 - tk, 0)
        rows = self._day_rows(day).copy()
        j = np.arange(24, 48)
        rows["temp_tokyo_c"], rows["temp_kanto_c"] = tt[24:], tk[24:]
        rows["rh_tokyo_pct"], rows["sun_kanto_h"] = rh[24:], sun[24:]
        rows["temp_kanto_24h_mean_c"] = [_seqsum(tk[k - 23: k + 1]) / 24 for k in j]
        rows["cooling_degrees"], rows["heating_degrees"] = cool[24:], heat[24:]
        rows["temp_kanto_max_today_c"], rows["temp_kanto_min_today_c"] = tk[24:].max(), tk[24:].min()
        rows["temp_kanto_3h_ago_c"] = tk[21:45]
        rows["heating_degrees_24h"] = [_seqsum(heat[k - 23: k + 1]) / 24 for k in j]
        rows["cooling_degrees_24h"] = [_seqsum(cool[k - 23: k + 1]) / 24 for k in j]
        return rows

    # ---- prediction ---------------------------------------------------------------------
    def predict(self, day, weather: Weather | None = None) -> Prediction:
        day = self.parse_day(day)
        actual = self.actual_weather(day)
        weather = weather or actual
        warnings = self.check_weather(day, weather)
        scenario = weather.as_dict() != actual.as_dict()
        rows = self._apply_weather(day, weather, actual) if scenario else self._day_rows(day)
        if rows[FEATURES].isna().any().any() or len(rows) != 24:
            raise InputError(f"Some data for {day:%d %b %Y} is missing, so it cannot be predicted.")

        pred = np.asarray(self.model.predict(rows[FEATURES]), dtype=float)
        base = (np.asarray(self.model.predict(self._day_rows(day)[FEATURES]), dtype=float) if scenario else pred)
        hours = np.arange(24)
        low = pred * (1 + np.array([self.band[h][0] for h in hours]))
        high = pred * (1 + np.array([self.band[h][1] for h in hours]))
        real = self._day_rows(day)
        supply = real["supply_gw"].to_numpy()
        usage = pred / supply * 100
        hourly = pd.DataFrame({"hour": hours, "predicted": pred, "low": low, "high": high,
                               "actual": real["demand_gw"].to_numpy(), "supply": supply, "usage_pct": usage,
                               "temp_tokyo": rows["temp_tokyo_c"].to_numpy()})

        peak_usage = float(usage.max())
        status, level = next((s, l) for limit, s, l in GRID_BANDS if peak_usage < limit)
        if peak_usage >= 100:
            hour = int(usage.argmax())
            warnings.append(f"At {hour:02d}:00 the predicted demand is {peak_usage:.0f} % of the supply TEPCO had "
                            "prepared for that hour. TEPCO would have to start extra power plants or ask people "
                            "to save electricity.")
        notes = []
        if scenario and weather.max_temp > actual.max_temp and pred.max() - base.max() < 0.5 and base.max() > 50:
            notes.append(f"The peak hardly moves because it is already close to the highest demand the model learned "
                         f"from ({RECORD_GW} GW); the extra heat shows up in the other hours instead.")
        error = None if scenario else float(np.mean(np.abs(pred - hourly["actual"]) / hourly["actual"]) * 100)
        return Prediction(
            day=day, weather=weather, actual_weather=actual, scenario=scenario,
            seen_in_training=day < TEST_START, hourly=hourly, peak_gw=float(pred.max()),
            peak_hour=int(pred.argmax()), min_gw=float(pred.min()), energy_gwh=float(pred.sum()),
            peak_usage_pct=peak_usage, grid_status=status, grid_level=level,
            actual_peak_gw=float(hourly["actual"].max()), actual_peak_hour=int(hourly["actual"].argmax()),
            error_pct=error, base_peak_gw=float(base.max()), base_energy_gwh=float(base.sum()), warnings=warnings,
            notes=notes)

    def day_info(self, day) -> dict:
        rows = self._day_rows(self.parse_day(day))
        r = rows.iloc[0]
        kinds = {1: "Golden Week", 2: "Obon", 3: "New Year holidays"}
        if r["holiday_period"] in kinds and not r["is_workday"]:
            kind = kinds[int(r["holiday_period"])]
        elif r["is_holiday"]:
            kind = "Public holiday"
        elif r["bridge_day"]:
            kind = "Bridge day"
        elif not r["is_workday"]:
            kind = "Weekend"
        else:
            kind = "Workday"
        return {"weekday": rows.index[0].strftime("%A"), "kind": kind, "season": r["season"]}

