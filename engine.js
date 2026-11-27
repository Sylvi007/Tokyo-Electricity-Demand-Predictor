/*
 * Prediction engine of the web version: a JavaScript port of predictor.py.
 * It builds the same 30 features, runs the same Gradient Boosting trees (model_trees.json)
 * and gives the same predictions as the Python app (checked by parity.js).
 */
(function (root) {
  "use strict";

  const LIMITS = { max_temp: [-15, 45], min_temp: [-20, 40], humidity: [0, 100], sunshine: [0, 14] };
  const NAMES = { max_temp: "Maximum temperature", min_temp: "Minimum temperature", humidity: "Humidity", sunshine: "Sunshine" };
  const UNITS = { max_temp: "°C", min_temp: "°C", humidity: "%", sunshine: "hours" };
  const RECORD_GW = 59.3;            // highest hourly demand in the training data (2 Aug 2022)
  const GRID_BANDS = [[92, "Stable", "good"], [97, "Tight", "warning"], [Infinity, "Very tight", "critical"]];
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December"];
  const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

  class InputError extends Error {}

  // Python's round(): uses the exact binary value, and only true ties (like 35.25) go to the even number
  function pyRound(x, nd) {
    const m = Math.pow(10, nd), y = x * m, f = Math.floor(y);
    if (y - f === 0.5 && (2 * f + 1) % Math.pow(5, nd) === 0 && (f + 0.5) / m === x) {
      return (f % 2 === 0 ? f : f + 1) / m;
    }
    return Number(x.toFixed(nd));
  }
  const fmt = (v) => String(Number(v.toFixed(2)));        // like Python's {:g} for these values

  function makeEngine(D, M) {
    const H = D.hourly, cal = D.daily;
    const start = Date.parse(D.start + "T00:00:00Z");
    const nDays = cal.is_workday.length;
    const firstDay = D.firstDay, lastDay = D.lastDay, testStart = D.testStart;


    // ---------- trees ----------
    const trees = M.trees.map((t) => ({
      f: Int32Array.from(t.feature), th: Float64Array.from(t.threshold), l: Int32Array.from(t.left),
      r: Int32Array.from(t.right), leaf: Uint8Array.from(t.leaf), ml: Uint8Array.from(t.missing_left),
      v: Float64Array.from(t.value),
    }));
    function predictRow(x) {
      let total = M.baseline;
      for (let k = 0; k < trees.length; k++) {
        const t = trees[k];
        let n = 0;
        while (!t.leaf[n]) {
          const val = x[t.f[n]];
          n = (Number.isNaN(val) ? t.ml[n] : val <= t.th[n]) ? t.l[n] : t.r[n];
        }
        total += t.v[n];
      }
      return total;
    }

    // ---------- dates ----------
    function parseDay(value) {
      if (value === null || value === undefined || String(value).trim() === "") throw new InputError("Please choose a date.");
      const s = String(value).trim();
      const ok = /^\d{4}-\d{2}-\d{2}$/.test(s) && !Number.isNaN(Date.parse(s + "T00:00:00Z")) &&
        new Date(s + "T00:00:00Z").toISOString().slice(0, 10) === s;
      if (!ok) throw new InputError(`“${s}” is not a valid date. Use the format YYYY-MM-DD, e.g. 2026-08-05.`);
      if (s < firstDay || s > lastDay) {
        throw new InputError(`Please choose a date between ${longDate(firstDay, true)} and ${longDate(lastDay, true)}. ` +
          "The model needs the demand from the week before, which only exists in that range.");
      }
      return s;
    }
    const dayIndex = (s) => Math.round((Date.parse(s + "T00:00:00Z") - start) / 86400000);
    function longDate(s, short) {
      const d = new Date(s + "T00:00:00Z");
      const dd = String(d.getUTCDate()).padStart(2, "0");
      return short ? `${dd} ${MONTHS[d.getUTCMonth()].slice(0, 3)} ${d.getUTCFullYear()}`
        : `${WEEKDAYS[(d.getUTCDay() + 6) % 7]}, ${dd} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
    }

    // ---------- weather ----------
    function actualWeather(day) {
      const i0 = dayIndex(parseDay(day)) * 24;
      let mx = -Infinity, mn = Infinity, rh = 0, sun = 0;
      for (let h = 0; h < 24; h++) {
        const t = H.temp_tokyo[i0 + h];
        if (t > mx) mx = t; if (t < mn) mn = t;
        rh += H.rh[i0 + h]; sun += H.sun[i0 + h];
      }
      return { max_temp: pyRound(mx, 1), min_temp: pyRound(mn, 1), humidity: pyRound(rh / 24, 0), sunshine: pyRound(sun, 1) };
    }

    function checkWeather(day, w) {
      for (const key of Object.keys(LIMITS)) {
        const v = w[key], [lo, hi] = LIMITS[key];
        if (typeof v !== "number" || Number.isNaN(v)) throw new InputError(`${NAMES[key]} must be a number.`);
        if (v < lo || v > hi) throw new InputError(`${NAMES[key]} must be between ${lo} and ${hi} ${UNITS[key]} (you entered ${fmt(v)}).`);
      }
      if (w.max_temp < w.min_temp) {
        throw new InputError(`The maximum temperature (${fmt(w.max_temp)} °C) is lower than the minimum (${fmt(w.min_temp)} °C). Please swap them.`);
      }
      const warnings = [];
      const month = Number(day.slice(5, 7));
      const [lo, hi] = D.monthRange[month];
      if (w.max_temp > hi + 2 || w.min_temp < lo - 2) {
        warnings.push(`This weather is outside what the model has seen for ${MONTHS[month - 1]} (${Math.round(lo)} to ` +
          `${Math.round(hi)} °C in Tokyo), so the prediction is less reliable. A tree-based model cannot go beyond the ` +
          "demand levels it learned from, so extreme what-ifs level off.");
      }
      if (w.max_temp - w.min_temp > 20) warnings.push("A difference of more than 20 °C within one day is very unusual for Tokyo.");
      return warnings;
    }

    // 48 hours (the day before + the day), weather possibly changed, then all features of the day
    function dayFeatures(day, w, actual) {
      const d = dayIndex(day), i0 = d * 24 - 24;
      const tt = [], tk = [], rh = [], sun = [];
      for (let j = 0; j < 48; j++) {
        tt.push(H.temp_tokyo[i0 + j]); tk.push(H.temp_kanto[i0 + j]); rh.push(H.rh[i0 + j]); sun.push(H.sun[i0 + j]);
      }
      if (w) {
        if (Math.abs(w.max_temp - actual.max_temp) > 0.05 || Math.abs(w.min_temp - actual.min_temp) > 0.05) {
          const t = tt.slice(24), tmin = Math.min(...t), tmax = Math.max(...t);
          for (let h = 0; h < 24; h++) {
            const nv = tmax - tmin < 0.1 ? t[h] + (w.max_temp + w.min_temp) / 2 - (tmax + tmin) / 2
              : w.min_temp + (t[h] - tmin) * (w.max_temp - w.min_temp) / (tmax - tmin);
            tt[24 + h] = nv; tk[24 + h] = tk[24 + h] + (nv - t[h]);
          }
        }
        if (Math.abs(w.humidity - actual.humidity) > 0.5) {
          let m = 0; for (let h = 24; h < 48; h++) m += rh[h]; m /= 24;
          for (let h = 24; h < 48; h++) rh[h] = Math.min(100, Math.max(1, rh[h] + w.humidity - m));
        }
        if (Math.abs(w.sunshine - actual.sunshine) > 0.05) {
          let s = 0; for (let h = 24; h < 48; h++) s += sun[h];
          const month = Number(day.slice(5, 7));
          for (let h = 0; h < 24; h++) {
            const shape = s > 0.05 ? sun[24 + h] / s : D.sunProfile[month][h];
            sun[24 + h] = Math.min(1, Math.max(0, shape * w.sunshine));
          }
        }
      }
      const cool = tk.map((v) => Math.max(v - 22, 0)), heat = tk.map((v) => Math.max(16 - v, 0));
      // real weather: the exact pandas values; changed weather: plain left-to-right sums (same as predictor.py)
      const roll = (arr, j, name) => {
        if (!w) return D.roll[name][d * 24 + j - 24];
        let s = 0; for (let k = j - 23; k <= j; k++) s += arr[k]; return s / 24;
      };
      const today = tk.slice(24), kmax = Math.max(...today), kmin = Math.min(...today);
      const date = new Date(day + "T00:00:00Z");
      const dow = (date.getUTCDay() + 6) % 7, month = date.getUTCMonth() + 1;
      const rows = [];
      for (let h = 0; h < 24; h++) {
        const j = 24 + h, i = d * 24 + h;
        rows.push([tt[j], tk[j], roll(tk, j, "tk24"), kmax, cool[j], heat[j], rh[j], sun[j],
          D.hourSin[h], D.hourCos[h], D.doySin[d], D.doyCos[d], h, dow, month,
          cal.is_workday[d], cal.is_holiday[d], cal.bridge_day[d], cal.prev_day_off[d], cal.next_day_off[d],
          cal.off_run_length[d], cal.holiday_period[d], kmin, tk[j - 3], roll(heat, j, "heat24"), roll(cool, j, "cool24"),
          H.demand[i - 48], H.demand[i - 168], D.d2mean[d], D.d2max[d]]);
      }
      return { rows, temps: tt.slice(24) };
    }

    // ---------- prediction ----------
    function predict(day, weather) {
      day = parseDay(day);
      const actual = actualWeather(day);
      weather = weather || actual;
      const warnings = checkWeather(day, weather);
      const scenario = Object.keys(actual).some((k) => weather[k] !== actual[k]);
      const f = dayFeatures(day, scenario ? weather : null, actual);
      const pred = f.rows.map(predictRow);
      const base = scenario ? dayFeatures(day, null, actual).rows.map(predictRow) : pred;
      const d = dayIndex(day), hourly = [];
      for (let h = 0; h < 24; h++) {
        const i = d * 24 + h;
        hourly.push({
          hour: h, predicted: pred[h], low: pred[h] * (1 + D.band[h][0]), high: pred[h] * (1 + D.band[h][1]),
          actual: H.demand[i], supply: H.supply[i], usage_pct: pred[h] / H.supply[i] * 100, temp_tokyo: f.temps[h],
        });
      }
      const argmax = (a) => a.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
      const argmin = (a) => a.reduce((bi, v, i, arr) => (v < arr[bi] ? i : bi), 0);
      const usage = hourly.map((r) => r.usage_pct), actualArr = hourly.map((r) => r.actual);
      const peakUsage = Math.max(...usage);
      const [, status, level] = GRID_BANDS.find(([limit]) => peakUsage < limit);
      if (peakUsage >= 100) {
        warnings.push(`At ${String(argmax(usage)).padStart(2, "0")}:00 the predicted demand is ${Math.round(peakUsage)} % of the ` +
          "supply TEPCO had prepared for that hour. TEPCO would have to start extra power plants or ask people to save electricity.");
      }
      const sum = (a) => a.reduce((s, v) => s + v, 0);
      const notes = [];
      if (scenario && weather.max_temp > actual.max_temp && Math.max(...pred) - Math.max(...base) < 0.5 && Math.max(...base) > 50) {
        notes.push(`The peak hardly moves because it is already close to the highest demand the model learned from ` +
          `(${RECORD_GW} GW); the extra heat shows up in the other hours instead.`);
      }
      const error = scenario ? null : sum(hourly.map((r) => Math.abs(r.predicted - r.actual) / r.actual)) / 24 * 100;
      return {
        day, weather, actual_weather: actual, scenario, seen_in_training: day < testStart, hourly,
        peak_gw: Math.max(...pred), peak_hour: argmax(pred), min_gw: Math.min(...pred), min_hour: argmin(pred),
        energy_gwh: sum(pred), peak_usage_pct: peakUsage, grid_status: status, grid_level: level,
        actual_peak_gw: Math.max(...actualArr), actual_peak_hour: argmax(actualArr), actual_energy_gwh: sum(actualArr),
        error_pct: error, base_peak_gw: Math.max(...base), base_energy_gwh: sum(base), warnings, notes,
      };
    }

    function dayInfo(day) {
      const d = dayIndex(parseDay(day));
      const kinds = { 1: "Golden Week", 2: "Obon", 3: "New Year holidays" };
      let kind;
      if (kinds[cal.holiday_period[d]] && !cal.is_workday[d]) kind = kinds[cal.holiday_period[d]];
      else if (cal.is_holiday[d]) kind = "Public holiday";
      else if (cal.bridge_day[d]) kind = "Bridge day";
      else if (!cal.is_workday[d]) kind = "Weekend";
      else kind = "Workday";
      return { weekday: WEEKDAYS[(new Date(day + "T00:00:00Z").getUTCDay() + 6) % 7], kind, season: cal.season[d] };
    }

    // Start-up check: predict every hour of the 2026 test period and compare with reality
    function selfCheck() {
      let ape = 0, n = 0, within = 0;
      for (let d = dayIndex(testStart); d < nDays; d++) {
        const day = new Date(start + d * 86400000).toISOString().slice(0, 10);
        const rows = dayFeatures(day, null, null).rows;
        for (let h = 0; h < 24; h++) {
          const p = predictRow(rows[h]), a = H.demand[d * 24 + h];
          ape += Math.abs(a - p) / a; if (Math.abs((a - p) / p) <= 0.03) within++; n++;
        }
      }
      const mape = ape / n * 100;
      return { hours: n, mape, within3: within / n * 100, ok: Math.abs(mape - D.check.test_mape) < 0.05 };
    }

    return { predict, actualWeather, dayInfo, parseDay, longDate, selfCheck, dayFeatures, predictRow, InputError,
      LIMITS, firstDay, lastDay };
  }

  const api = { makeEngine, InputError, pyRound };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DemandEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
