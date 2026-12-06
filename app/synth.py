"""Synthetic stand-in data with the same schema as the real inputs. NOT real observations."""
import numpy as np
import pandas as pd

from .indices import add_indices

PROFILE = np.array([15, 10, 8, 5, 15, 120, 300, 280, 160, 40, 10, 8], float)  # mm per month
CROPS = {"soybean": (9, "spei3", 1000, 0.12), "wheat": (2, "spei6", 2500, 0.10)}


def _ewm(a, span):
    return pd.Series(a).ewm(span=span).mean().to_numpy()


def synth(seed=7, n_districts=20, y0=2001, y1=2017):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{y0}-01-01", f"{y1}-12-01", freq="MS")
    mi, yi = dates.month.values - 1, dates.year.values - y0
    wet = np.clip(rng.normal(1, 0.25, y1 - y0 + 1), 0.45, 1.6)
    frames = []
    for d in range(n_districts):
        yf = np.clip(wet * rng.normal(1, 0.12, len(wet)), 0.4, 1.7)[yi]
        precip = PROFILE[mi] * rng.uniform(0.8, 1.2) * yf * rng.gamma(4.0, 0.25, len(dates))
        tmean = 26 + 8 * np.sin(2 * np.pi * (mi - 1) / 12) + 2 * (1 - yf) + rng.normal(0, 0.8, len(dates))
        pet = np.clip(3.2 * tmean + rng.normal(0, 5, len(dates)), 20, None)
        ndvi = np.clip(0.2 + 0.55 * (1 - np.exp(-_ewm(precip, 3) / 120)) + rng.normal(0, 0.02, len(dates)), 0.05, 0.9)
        sm = np.clip(0.1 + 0.3 * (1 - np.exp(-_ewm(precip, 4) / 100)) + rng.normal(0, 0.01, len(dates)), 0.02, 0.5)
        frames.append(pd.DataFrame(dict(district=f"District {d + 1:02d}", date=dates, precip_mm=precip,
                                        tmean_c=tmean, pet_mm=pet, ndvi=ndvi, soil_moisture=sm)))
    monthly = pd.concat(frames, ignore_index=True)
    idx, rows = add_indices(monthly), []
    for crop, (month, col, base, eff) in CROPS.items():
        for dist, g in idx[idx.date.dt.month == month].groupby("district"):
            b = base * rng.uniform(0.9, 1.1)
            for date, z in zip(g.date, g[col]):
                z = 0.0 if np.isnan(z) else z
                rows.append(dict(district=dist, year=date.year, crop=crop,
                                 yield_kg_ha=b * (1 + 0.02 * (date.year - y0)) * (1 + eff * z) + rng.normal(0, 0.04 * b)))
    return monthly, pd.DataFrame(rows)
