"""
Exports the trained model and the data for the web version (index.html + engine.js).

  model_trees.json  every tree of the Gradient Boosting model (also the Python fallback, see predictor.py)
  data.json         hourly weather and demand, daily calendar features, uncertainty band, model check values

Run again only if the model or the data changes:  python export_web.py
"""
import json

import joblib
import numpy as np

from predictor import DATA_FILE, FIRST_DAY, LAST_DAY, MODEL_FILE, TREES_FILE, DemandPredictor, FEATURES, TEST_START

HERE = TREES_FILE.parent


def export_trees():
    model = joblib.load(MODEL_FILE)["model"]
    trees = []
    for (tree,) in model._predictors:
        n = tree.nodes
        trees.append({"feature": n["feature_idx"].astype(int).tolist(),
                      "threshold": [float(v) for v in n["num_threshold"]],
                      "left": n["left"].astype(int).tolist(), "right": n["right"].astype(int).tolist(),
                      "leaf": n["is_leaf"].astype(int).tolist(),
                      "missing_left": n["missing_go_to_left"].astype(int).tolist(),
                      "value": [float(v) for v in n["value"]]})
    spec = {"model": "HistGradientBoostingRegressor (scikit-learn)", "features": FEATURES,
            "baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}
    TREES_FILE.write_text(json.dumps(spec, separators=(",", ":")))
    return len(trees)


def export_data(P: DemandPredictor):
    d = P.data
    days = d.index.normalize()
    first = d.groupby(days).first()
    cal_cols = ["is_workday", "is_holiday", "bridge_day", "prev_day_off", "next_day_off", "off_run_length",
                "holiday_period"]
    data = {
        "start": str(d.index[0].date()), "firstDay": str(FIRST_DAY), "lastDay": str(LAST_DAY),
        "testStart": str(TEST_START),
        "hourly": {"temp_tokyo": d["temp_tokyo_c"].tolist(), "temp_kanto": d["temp_kanto_c"].tolist(),
                   "rh": d["rh_tokyo_pct"].tolist(), "sun": d["sun_kanto_h"].tolist(),
                   "demand": d["demand_gw"].tolist(), "supply": d["supply_gw"].tolist()},
        "daily": {c: first[c].astype(int).tolist() for c in cal_cols} | {"season": first["season"].tolist()},
        # exact sin/cos values from numpy, because the last digit of JavaScript's Math.sin can differ
        "hourSin": d["hour_sin"].iloc[:24].tolist(),
        "hourCos": d["hour_cos"].iloc[:24].tolist(),
        "doySin": first["doy_sin"].tolist(), "doyCos": first["doy_cos"].tolist(),
        # the real-weather rolling averages and the "2 days ago" demand exactly as pandas computed them
        "roll": {"tk24": d["temp_kanto_24h_mean_c"].tolist(), "heat24": d["heating_degrees_24h"].tolist(),
                 "cool24": d["cooling_degrees_24h"].tolist()},
        "d2mean": first["demand_d2_mean"].fillna(0).tolist(), "d2max": first["demand_d2_max"].fillna(0).tolist(),
        "band": [list(P.band[h]) for h in range(24)],
        "monthRange": {str(m): list(v) for m, v in P.month_range.items()},
        "sunProfile": {str(m): v.tolist() for m, v in P.sun_profile.items()},
        "check": {"test_mape": P.test_mape, "within3": P.test_within3},
    }
    (HERE / "data.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    n = export_trees()
    export_data(DemandPredictor())
    print(f"Exported {n} trees and the data from {DATA_FILE.name}.")
