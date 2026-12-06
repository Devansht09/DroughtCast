# DroughtCast

**Machine-learning drought forecasting and crop yield prediction for Madhya Pradesh, India.**

DroughtCast forecasts district-level drought one to three months ahead and predicts soybean and wheat yield for 37 districts of Madhya Pradesh. Everything is validated with a strict rolling backtest, so the numbers below are out-of-sample results, not training fit. A FastAPI backend serves the results to an interactive dashboard.

> Academic project supervised by **Dr Kavitha Rajayogan**.

---

## Summary

Madhya Pradesh is largely rainfed and is one of India's main soybean (kharif) and wheat (rabi) producers, so late or missed drought warnings translate directly into crop losses. DroughtCast turns open climate, satellite and yield data into two things a planner can use:

1. **A drought outlook per district**: the expected SPEI-3 (a standard drought index) for the coming months, with the probability of drought.
2. **A yield prediction per district and crop**: the expected yield, how far each year's actual yield deviated from it, and a plain-language reason when a large miss lines up with an observed weather anomaly.

The project reports what works and what does not. The 1 and 2 month drought forecasts clearly beat the baselines. The 3 month forecast does not, and wheat yield cannot be improved beyond its trend with climate data alone.

## Results

Rolling-origin backtest on real data: 37 districts, test years 2008 to 2017, every model fitted only on data available before each test year.

| Task | Baseline | DroughtCast |
|---|---|---|
| SPEI-3, 1 month ahead | persistence: RMSE 0.839, drought F1 0.49 | **RMSE 0.590, F1 0.71, ROC AUC 0.95** |
| SPEI-3, 2 months ahead | persistence: RMSE 1.154, drought F1 0.33 | **RMSE 0.853, F1 0.53, ROC AUC 0.86** |
| SPEI-3, 3 months ahead | climatology: RMSE 1.137 | RMSE 1.136, no skill beyond climatology |
| Soybean yield | trend: RMSE 381 kg/ha | **373 kg/ha** |
| Wheat yield | trend: RMSE 568 kg/ha | 568 kg/ha (trend only) |

Honest limits:
- Yield gains are small. Even a model that knew each year's statewide yield anomaly exactly would only cut soybean error to about 357 kg/ha and wheat to about 579 kg/ha, so most of the remaining error is district-level noise in the yield statistics.
- Wheat in Madhya Pradesh is mostly irrigated, and its jump after 2013 is not climate-driven, which is why no climate model improved on the trend.
- Longer-lead drought skill would need large-scale climate drivers (ENSO, Indian Ocean Dipole), which are not yet included.

## Features

- **Drought indices:** SPI and SPEI at 1, 3 and 6 month scales, computed per district and calendar month.
- **Drought forecast:** ensemble streamflow prediction (ESP) style forecasts with a drought probability.
- **Yield prediction:** per-district trend plus a ridge model on growth-stage climate anomalies, with the best option chosen per crop by backtest.
- **Explained misses:** large yield and drought misses are matched against observed anomalies (for example "dry spell at flowering").
- **Strict validation:** rolling-origin backtest, with persistence, climatology and trend baselines reported next to every model.
- **Dashboard and REST API:** a single-page dashboard (drought history, yield versus prediction, and the biggest misses per district) plus JSON endpoints.
- **Reproducible data pipeline:** scripts to pull climate and satellite data from Google Earth Engine and merge them with ICRISAT yields.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, FastAPI, Uvicorn, Chart.js, Google Earth Engine (data export), pytest.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Devansht09/DraughtCast.git
cd DraughtCast
pip install -r requirements.txt
uvicorn app.api:create_app --factory
```

Open http://127.0.0.1:8000.

On first start the app runs the backtest and trains the models (about one minute). To retrain later, delete the `models/` and `data/processed/` folders and start the app again. To run the tests:

```bash
python -m pytest -q
```

If no real data is present in `data/raw/`, the app falls back to synthetic data and shows a "Demo mode" banner. Synthetic results only prove that the pipeline runs and are not scientific results.

## Using your own data

1. **Climate and satellite data.** Run `scripts/export_districts.js` in the [Earth Engine code editor](https://code.earthengine.google.com) once per period (for example 1981 to 1993, 1994 to 2005, 2006 to 2017), run the export tasks and download the CSVs from Google Drive. The script averages CHIRPS rainfall, ERA5-Land temperature and soil moisture, and MODIS NDVI over each district, weighted by cropland.
2. **Yield data.** Download the district-level area, production and yield CSV from the [ICRISAT District Level Database](https://doi.org/10.21421/D2/XFB1BZ).
3. **Build the model inputs:**
   ```bash
   python scripts/prepare_real_data.py --gee a.csv b.csv c.csv --icrisat "ICRISAT-District Level Data.csv"
   ```
4. Delete `models/` and `data/processed/`, then start the app again.

### Input schema

`data/raw/district_monthly.csv` needs `district, date, precip_mm, tmean_c`. These optional columns are used when present: `tmax_c, tmin_c` (Hargreaves PET), `lat`, `ndvi`, `soil_moisture`, `pet_mm`, `heavy_rain_days`, `dry_days`, `hot_days`. NDVI may be missing before 2000, when MODIS starts.

`data/raw/yield.csv` needs `district, year, crop (soybean or wheat), yield_kg_ha`.

**District boundaries.** ICRISAT reports yields on 1966 district boundaries, so `prepare_real_data.py` merges newer districts back into their parents (for example Anuppur and Umaria into Shahdol, Harda into Hoshangabad). All 37 ICRISAT districts then have matching climate data.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DC_DATA` | `./data` | Folder holding `raw/` and `processed/` |
| `DC_MODELS` | `./models` | Where trained models and `metrics.json` are saved |
| `DC_FIRST_TEST` | automatic | First test year of the rolling backtest (default: the last 10 years) |
| `DC_PET` | `auto` | PET method: `auto`, `thornthwaite` or `era5` |

## Method

- **Indices.** SPI (gamma, Thom fit) and SPEI (log-logistic, probability-weighted moments) are standardised per district and calendar month. PET is Hargreaves when `tmax_c` and `tmin_c` exist, otherwise Thornthwaite. The ERA5 `potential_evaporation` option (`DC_PET=era5`) is about twice the real PET for this region and is not recommended.
- **Drought forecast (ESP).** For a forecast issued in month t, the months of the target SPEI-3 window that are already observed are kept, and every historical year supplies one plausible sequence for the months still to come. Each member is standardised. The ensemble mean is the forecast and the share of members below -1 is the drought probability. Trained models (ridge, gradient boosting) are evaluated alongside but did worse out of sample, so they are not served.
- **Yield.** A per-district linear trend, extrapolated walk-forward (each year's trend uses only earlier years), plus where it helps a ridge model on growth-stage climate anomalies (rain at sowing, flowering and pod fill, soil moisture, NDVI, heat). The trend window (10 or 15 years) and model (trend only, ridge, ensemble) are chosen per crop by backtest RMSE. Current choice: soybean uses a 15-year trend plus ridge, wheat uses a 10-year trend only.
- **Reasons for large misses** (`app/explain.py`). When actual yield is more than 20% off the prediction, observed anomalies that push in the same direction are listed, plus a note when most districts missed the same way that year (a statewide shift). If nothing in the data matches, the reason is left empty. Drought misses larger than 1 SPEI unit get the rainfall that followed.
- **Validation.** One fold per test year, with at least 9 years of training data. In every fold, indices, anomalies, trends and models are fitted only on earlier data. `models/metrics.json` holds every model, the baselines (persistence, climatology, trend) and per-year scores.

## Project structure

```
app/
  api.py          FastAPI app and endpoints
  config.py       Paths and environment settings
  indices.py      SPI, SPEI and PET calculations
  features.py     Drought and growth-stage yield features
  train.py        Backtest, model selection and training
  explain.py      Plain-language reasons for large misses
  synth.py        Synthetic demo data
frontend/         Single-page dashboard (Chart.js)
scripts/
  export_districts.js     Earth Engine export of district climate data
  prepare_real_data.py    Merges climate and ICRISAT yields into model inputs
tests/            Index maths, leakage checks, district merging, API tests
data/, models/    Input data, processed outputs and trained models
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Service status and data source |
| `GET /api/metrics` | Backtest metrics for all models and baselines |
| `GET /api/districts` | List of districts |
| `GET /api/drought/forecast` | Latest drought outlook per district |
| `GET /api/drought/history/{district}` | SPEI history for a district |
| `GET /api/drought/backtest/{district}` | Past forecasts versus observed SPEI |
| `GET /api/yield/{crop}/{district}` | Actual and predicted yield with `deviation_pct` and `reason` |

## Data sources

| Data | Source |
|---|---|
| Rainfall | [CHIRPS](https://www.chc.ucsb.edu/data/chirps) |
| Temperature, soil moisture | [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) |
| Vegetation (NDVI) | [MODIS MOD13Q1](https://lpdaac.usgs.gov/products/mod13q1v061/) |
| Crop yield | [ICRISAT District Level Data](https://doi.org/10.21421/D2/XFB1BZ) (Nedumaran et al., 2021, CC BY 4.0) |

## Team

| Name | Registration number |
|---|---|
| Ekash K Ananjan | 24BHI10052 |
| G Gokul | 24BAC10062 |
| Devansh Nirajkumar Trivedi | 24BHI10062 |
| Karunya Pandey | 24BCE10825 |
| Kabir Pandey | 24BCE10855 |
| Kapil Ramnani | 24BCE11061 |

Supervisor: Dr Kavitha Rajayogan
