# ⚡ Tokyo Electricity Demand Predictor

[![Tests](https://github.com/Sylvi007/Tokyo-Electricity-Demand-Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/Sylvi007/Tokyo-Electricity-Demand-Predictor/actions/workflows/tests.yml)

A web application that turns a trained machine learning model into something anyone can use. **Pick a day and the weather, and the model predicts the electricity demand in the Tokyo (TEPCO) area for every hour of that day.** It also shows how sure it is, how close it came to what really happened, and how tight the power grid would be.

| | Live link |
|---|---|
| 🌐 **Web app** (runs in any browser, also on phones) | **https://sylvi007.github.io/Tokyo-Electricity-Demand-Predictor/** |
| 📊 **Streamlit app** (the Python version) | **https://tokyo-demand-predictor.streamlit.app/** |

![Streamlit app](screenshot_streamlit_app.png)

## What you can do with it

1. **Pick a day** between 8 Apr 2022 and 12 Oct 2026, or click an example (hottest day of 2026, a cold winter workday, Golden Week, the latest day).
2. **Set the weather.** The app starts with the real weather of that day. Change the max and min temperature, humidity or sunshine to ask *“what if it had been 3 °C hotter?”*.
3. **Read the result:**
   - the predicted demand for each hour, with a band showing where the real demand usually falls
   - the predicted peak, the lowest hour and the energy used in the day
   - the **grid status**, using TEPCO's bands: *Stable* below 92 % of the supply TEPCO prepared, *Tight* 92–97 %, *Very tight* from 97 %
   - the real demand and the error on that day, an hourly table and a CSV download

| What-if: the same day, 3 °C hotter | Clear message for bad input |
|---|---|
| ![What-if](screenshot_streamlit_whatif.png) | ![Input error](screenshot_input_error.png) |

| Web app | On a phone |
|---|---|
| ![Web app](screenshot_web_app.png) | ![Phone](screenshot_web_mobile.png) |

## How it works

```
 Your input            Processing                         Model                          Result
 ───────────           ──────────────────────────         ────────────────────           ───────────────────────────
 day                   check the input                    tuned Gradient Boosting        24 hourly predictions
 max / min temp   ──►  build the 30 features the     ──►  (1,000 trees, trained     ──►  + 80 % band, peak, energy,
 humidity              model was trained on               Apr 2022 – Dec 2025)           grid status, error vs. reality
 sunshine
```

**The features** (built in `predictor.py`, exactly like in training):
- **Calendar:** hour, day of week, month, workday or holiday, bridge days, days off before and after, length of the holiday block, Golden Week / Obon / New Year
- **Weather:** Tokyo and Kanto temperature for every hour, the 24-hour average, the day's max and min, the temperature 3 hours earlier, heating and cooling degrees, humidity, sunshine
- **Recent demand:** the same hour 2 days and 1 week earlier, and the average and peak 2 days earlier

When you change the weather, the app keeps the real shape of that day's temperature curve and stretches it to your min and max, then rebuilds every weather feature.

**The model** is the final model from [Tokyo-Electricity-Demand-Model-Improvement](https://github.com/Sylvi007/Tokyo-Electricity-Demand-Model-Improvement), a scikit-learn `HistGradientBoostingRegressor`. On the **2026 test period** (6,840 hours it never saw during training):

| Metric | Value |
|---|---:|
| Average error (MAPE) | **2.02 %** |
| Average error in GW (MAE) | 0.64 GW |
| RMSE | 0.91 GW |
| R² | 0.982 |
| Hours predicted within 3 % | 78 % |

**The band** around the prediction is where the real demand fell 80 % of the time in that test, for each hour of the day.

## Input validation and error handling

| Situation | What the app does |
|---|---|
| No date, a wrong date (e.g. 2026-02-30) or text | Red message: *Please choose a date* / *not a valid date* |
| Date outside 8 Apr 2022 – 12 Oct 2026 | Red message explaining that the model needs the week before the day |
| Max temperature lower than the min | Red message: *Please swap them*, and the fields turn red |
| Temperature, humidity or sunshine out of range, or empty | Red message with the allowed range |
| Unusual weather for that month | Yellow warning: the prediction is less reliable |
| Predicted demand above the supply TEPCO prepared | Yellow warning explaining what that would mean |
| A day the model was trained on (before 2026) | A note that its accuracy will look better than it really is |
| Model file cannot be opened (e.g. another scikit-learn version) | The app switches to the same trees saved in `model_trees.json`, which give identical predictions |
| Data or model missing | A clear error instead of a crash |

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app (interface) |
| `predictor.py` | Loads the model and data, checks the input, builds the features, predicts |
| `final_model.joblib` | The trained Gradient Boosting model |
| `tokyo_hourly_clean.csv.gz` | Hourly demand, supply and weather, 1 Apr 2022 – 12 Oct 2026 (39,744 hours) |
| `index.html`, `engine.js` | The web app: the same model running in the browser, no server needed |
| `model_trees.json`, `data.json` | The model's trees and the data for the web app (made by `export_web.py`) |
| `export_web.py` | Re-creates `model_trees.json` and `data.json` |
| `test_predictor.py`, `parity.js` | Automatic tests (23), including Python vs. web comparison |
| `requirements.txt` | Exact library versions for deployment |
| `.streamlit/config.toml` | Dark theme |
| `.github/workflows/tests.yml` | Runs all tests on GitHub after every change |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py                  # Streamlit app at http://localhost:8501

python -m http.server 8000            # web app at http://localhost:8000
```

Run the tests (needs `pip install pytest`; the web comparison test also needs Node.js):

```bash
python -m pytest -v
```

## Deployment

### Getting the project ready for production

- **Clean code:** no debug prints or unused code (checked with `pyflakes`). Everything is in 2 small modules: `predictor.py` (logic) and `app.py` (interface).
- **Input validation:** every input is checked before the model runs (see the table above).
- **Tests:** 23 automatic tests covering model loading, accuracy, sensible predictions, bad input, the web version and the Streamlit app itself.
- **Exact requirements:** `requirements.txt` pins every library version, so the deployed app opens the model exactly as it was saved. Tested in a brand-new empty Python environment.
- **Start-up self-check:** every time the app starts, it re-predicts all 6,840 test hours and compares the error with the known 2.02 %. The result is shown at the top right (*Model ready · test error 2.02 %*) and in the *Model check* tab.
- **Fallback model:** if `final_model.joblib` cannot be opened, the app uses `model_trees.json` instead (tested to give identical predictions).
- **Continuous testing:** GitHub Actions runs all the tests after every upload (badge at the top).

### Platforms

| Version | Platform | Why |
|---|---|---|
| Streamlit app | **Streamlit Community Cloud** (free) | Runs the real Python model from this repository; redeploys by itself after every change |
| Web app | **GitHub Pages** (free) | Static files only. The model's 1,000 trees run in the visitor's browser (`engine.js`), so it is instant and works on phones |

### Verifying the deployed version

| Check | How | Result |
|---|---|---|
| Project runs | Streamlit app and web app open without errors | ✅ |
| Model loads correctly | Status shows *Model ready · test error 2.02 %*; *Model check* tab says *passed* | ✅ |
| User input works | Change the day, the temperatures, humidity and sunshine; try −3 °C / +3 °C / Reset | ✅ |
| Predictions work | 23 Jul 2026: predicted peak 57.0 GW vs. real 56.3 GW, error 1.3 % | ✅ |
| Errors are handled | Min temperature 38 °C above max 35.9 °C → red message, no crash | ✅ |
| Web = Python | `parity.js`: identical predictions on 240 days and what-ifs (difference below 0.000001 GW) | ✅ |
| Phone layout | Web app checked at 390 px wide | ✅ |

## Limitations

- Only days between 8 Apr 2022 and 12 Oct 2026 can be predicted, because the model needs the real demand from 2 days and 1 week earlier.
- The model is tree-based, so it cannot predict above the highest demand it learned from (59.3 GW on 2 Aug 2022). Extreme what-ifs level off, and the app says so.
- The grid status compares with the supply TEPCO actually prepared for that day. For a much hotter what-if, TEPCO would have prepared more.

## Data

Demand and supply: TEPCO Power Grid “でんき予報”. Weather: Japan Meteorological Agency (気象庁). Data © TEPCO Power Grid and JMA (processed), compiled through [kaseee/tokyo-grid-lab](https://github.com/kaseee/tokyo-grid-lab).

Earlier steps of this project: [prediction model](https://github.com/Sylvi007/Tokyo-Electricity-Demand-Prediction) → [model evaluation and improvement](https://github.com/Sylvi007/Tokyo-Electricity-Demand-Model-Improvement) → **this app**.
