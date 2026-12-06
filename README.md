# DroughtCast

District-level drought forecasting (SPEI-3, 1-3 months ahead) and crop yield prediction (soybean, wheat) for Madhya Pradesh.
Stack: Python (pandas, scikit-learn), FastAPI backend, single-page dashboard (Chart.js).

## Run
    pip install -r requirements.txt
    python -m pytest -q                    # optional: run tests
    uvicorn app.api:create_app --factory   # open http://127.0.0.1:8000

On first start it runs the backtest and trains the models (about 1 minute). Delete `models/` and `data/processed/` to retrain.

## Important: demo data
With no real data in `data/raw/`, the app generates synthetic data and shows a "Demo mode" banner.
Synthetic results only prove the pipeline works. They are not scientific results.

## Real data, step by step
1. Run `scripts/export_districts.js` in https://code.earthengine.google.com (once per period, e.g. 1981-1993, 1994-2005,
   2006-2017), run the export tasks and download the CSVs from Google Drive.
2. Download the ICRISAT district-level CSV from http://data.icrisat.org/dld/ (area, production and yield file).
3. `python scripts/prepare_real_data.py --gee a.csv b.csv c.csv --icrisat "ICRISAT-District Level Data.csv"`
4. Delete `models/` and `data/processed/`, then start the app again.

`data/raw/district_monthly.csv` needs `district, date, precip_mm, tmean_c`; optional columns are used when present:
`tmax_c, tmin_c` (Hargreaves PET), `lat`, `ndvi`, `soil_moisture`, `pet_mm`, `heavy_rain_days`, `dry_days`, `hot_days`.
NDVI may be missing before 2000 (MODIS starts then).
`data/raw/yield.csv`: `district, year, crop (soybean|wheat), yield_kg_ha`.

**District boundaries.** ICRISAT reports yields on 1966 district boundaries. `prepare_real_data.py` merges the post-1966
districts (e.g. Anuppur and Umaria into Shahdol, Harda into Hoshangabad) back into their parents, so all 37 ICRISAT
districts get matching climate data. The current Earth Engine script does this merge itself and weights by cropland.

## Method
- **Indices.** SPI (gamma, Thom fit) and SPEI (log-logistic, probability-weighted moments) at 1, 3 and 6 months, per district
  and calendar month. PET is Hargreaves when `tmax_c`/`tmin_c` exist, otherwise Thornthwaite (`DC_PET=era5` uses the
  ERA5 `potential_evaporation`, which is about twice the real PET for this region and is not recommended).
- **Drought forecast (ESP).** For a forecast issued in month t, the months of the target SPEI-3 window that are already
  observed are kept, and every historical year supplies one plausible sequence for the months still to come. Each member
  is standardised; the ensemble mean is the forecast and the share of members below -1 is the drought probability.
  Trained models (ridge, gradient boosting) are evaluated alongside but did worse out of sample, so they are not served.
- **Yield.** Per-district linear trend, extrapolated walk-forward (each year's trend uses only earlier years), plus,
  where it helps, a ridge model on growth-stage climate anomalies (rain at sowing/flowering/pod fill, soil moisture,
  NDVI, heat). The trend window (10 or 15 years) and model (trend only, ridge, ensemble) are chosen per crop by
  backtest RMSE. Current choice on the real data: soybean = 15-year trend + ridge; wheat = 10-year trend only (no climate
  model improved it; wheat in MP is mostly irrigated and its 2013+ jump is not climate-driven).
- **Reasons for large misses** (`app/explain.py`). When actual yield is more than 20% off the prediction, the observed
  anomalies that push in the same direction are listed (e.g. "very wet June-August", "heat in March during grain
  filling"), plus a note when most districts missed the same way that year (statewide shift). If nothing in the data
  matches, the reason is left empty. Drought backtest misses larger than 1 SPEI unit get the rainfall that followed.
- **Validation.** Rolling-origin backtest: one fold per test year (default: the last 10 years, at least 9 years of
  training data). In every fold, indices, anomalies, trends and models are fitted only on earlier data.
  `models/metrics.json` has every model, the baselines (persistence, climatology, trend) and per-year scores.

## Results on the real data (1981-2017 export, backtest 2008-2017, 37 districts)
| Task | Baseline | DroughtCast |
|---|---|---|
| SPEI-3, 1 month ahead | persistence RMSE 0.839, drought F1 0.49 | **RMSE 0.590, F1 0.71, ROC AUC 0.95** |
| SPEI-3, 2 months ahead | persistence RMSE 1.154, F1 0.33 | **RMSE 0.853, F1 0.53, AUC 0.86** |
| SPEI-3, 3 months ahead | climatology RMSE 1.137 | 1.136: no skill beyond climatology |
| Soybean yield | trend RMSE 381 kg/ha | **373 kg/ha** |
| Wheat yield | trend RMSE 568 kg/ha | 568 kg/ha (trend only) |

PET is Hargreaves (from the export's tmax/tmin). The daily extras (heavy-rain, dry and hot days) did not improve any
yield backtest, so they are used only to explain misses.

Limits: even a model that knew each year's statewide yield anomaly exactly would cut soybean error only to ~357 and wheat
to ~579 kg/ha, so most remaining yield error is district-level noise in the yield statistics. The 3-month drought
forecast has no skill; better long-lead skill would need large-scale climate drivers (ENSO, Indian Ocean Dipole).

## API
GET /api/health, /api/metrics, /api/districts, /api/drought/forecast, /api/drought/history/{district},
/api/drought/backtest/{district}, /api/yield/{crop}/{district} (includes `deviation_pct` and `reason`)
