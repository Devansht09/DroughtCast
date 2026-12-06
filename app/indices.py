"""Standardised drought indices (SPI, SPEI), potential evapotranspiration and per-district anomalies.

Every distribution, climatology and anomaly is fitted only on dates before `fit_until`, then applied to all dates,
so evaluation folds never see their own test years.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gamma as gfn

LAT_DEFAULT = 23.5  # centre of Madhya Pradesh; used when the data has no `lat` column
PET_METHOD = os.getenv("DC_PET", "auto")  # auto (Hargreaves if tmax/tmin exist, else Thornthwaite), thornthwaite, era5
ANOMALY_COLS = {"ndvi": "ndvi_z", "soil_moisture": "sm_z", "tmean_c": "tmean_z", "tmax_c": "tmax_z"}
ESP_LEADS = (1, 2, 3)  # forecast leads (months) for the ensemble drought forecast


# ---------- potential evapotranspiration ----------

def _sun(lat, month):
    """Daylength (h) and extraterrestrial radiation (MJ m-2 day-1) at mid-month, FAO-56 equations."""
    j = np.asarray(month) * 30.4 - 15.2
    phi = np.radians(lat)
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    ra = 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    return 24 / np.pi * ws, ra


def hargreaves(m):
    """Hargreaves-Samani reference ET (mm/month). Needs monthly means of daily tmax and tmin."""
    lat = m["lat"] if "lat" in m else LAT_DEFAULT
    _, ra = _sun(lat, m.date.dt.month)
    rng = np.clip(m.tmax_c - m.tmin_c, 0, None)
    return 0.0023 * 0.408 * ra * (m.tmean_c + 17.8) * np.sqrt(rng) * m.date.dt.days_in_month


def thornthwaite(m, fit):
    """Thornthwaite PET (mm/month); heat index from each district's training-period monthly mean temperature."""
    lat = m["lat"] if "lat" in m else LAT_DEFAULT
    clim = m[fit].groupby(["district", m.date.dt.month]).tmean_c.mean()
    heat = ((np.clip(clim, 0, None) / 5) ** 1.514).groupby(level=0).sum()
    i = m.district.map(heat)
    a = 6.75e-7 * i ** 3 - 7.71e-5 * i ** 2 + 1.792e-2 * i + 0.49239
    t = np.clip(m.tmean_c, 0, None)
    raw = np.where(t < 26.5, 16 * (10 * t / i) ** a, -415.85 + 32.24 * t - 0.43 * t ** 2)
    hours, _ = _sun(lat, m.date.dt.month)
    return pd.Series(raw * hours / 12 * m.date.dt.days_in_month / 30, index=m.index)


def pet(m, fit, method=None):
    method = method or PET_METHOD
    if method == "era5":
        return m["pet_mm"]
    has_range = {"tmax_c", "tmin_c"} <= set(m) and m[["tmax_c", "tmin_c"]].notna().all().all()
    if method == "hargreaves" or (method == "auto" and has_range):
        return hargreaves(m)
    return thornthwaite(m, fit)


# ---------- distribution fitting ----------

def _gamma_thom(pos):
    """Thom (1958) maximum-likelihood approximation for the gamma distribution, the standard SPI fit."""
    mean = pos.mean()
    a_ = np.log(mean) - np.mean(np.log(pos))
    alpha = (1 + np.sqrt(1 + 4 * a_ / 3)) / (4 * a_)
    return alpha, mean / alpha


def _loglogistic(v):
    """3-parameter log-logistic fitted by unbiased probability-weighted moments (Vicente-Serrano et al. 2010)."""
    n = len(v)
    x, i = np.sort(v), np.arange(1, n + 1)
    w0 = x.mean()
    w1 = np.sum((n - i) / (n - 1) * x) / n
    w2 = np.sum((n - i) * (n - i - 1) / ((n - 1) * (n - 2)) * x) / n
    beta = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
    g = gfn(1 + 1 / beta) * gfn(1 - 1 / beta)
    alpha = (w0 - 2 * w1) * beta / g
    gam = w0 - alpha * g
    if not (beta > 1 and alpha > 0 and np.isfinite(gam)):
        return None

    def cdf(u):
        u = np.asarray(u, float)
        d = np.where(u > gam, u - gam, 1.0)
        return np.where(u > gam, 1 / (1 + (alpha / d) ** beta), 0.0)
    return cdf


def fit_z(train, method):
    """Returns a function mapping values to z-scores, fitted on `train`. Rank-based if the parametric fit is poor."""
    train = train[np.isfinite(train)]
    if len(train) < 8:
        return None
    cdf = None
    with np.errstate(all="ignore"):
        try:
            if method == "spi":
                q, pos = float(np.mean(train <= 0)), train[train > 0]
                if len(pos) >= 5 and np.ptp(pos) > 0:
                    a, b = _gamma_thom(pos)
                    cdf = lambda u: q + (1 - q) * stats.gamma.cdf(np.maximum(u, 0), a, scale=b)  # noqa: E731
            else:
                cdf = _loglogistic(train)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            cdf = None
        if cdf is not None:
            zt = stats.norm.ppf(np.clip(cdf(train), 1e-3, 1 - 1e-3))
            if not np.all(np.isfinite(zt)) or np.abs(zt).max() > 2.8:
                cdf = None
    if cdf is None:
        xs = np.sort(train)
        pp = (np.arange(1, len(xs) + 1) - 0.44) / (len(xs) + 0.12)
        cdf = lambda u: np.interp(u, xs, pp)  # noqa: E731
    return lambda u: stats.norm.ppf(np.clip(cdf(u), 1e-3, 1 - 1e-3))


# ---------- indices ----------

def _standardise(keys, acc, fit, method):
    """Standardise `acc` per (district, calendar month) group. Returns z and the fitted transform per group."""
    z, fns = np.full(len(acc), np.nan), {}
    for key, pos in pd.Series(np.arange(len(acc))).groupby(keys).groups.items():
        pos = np.asarray(pos)
        vals = acc[pos]
        f = fit_z(vals[fit[pos]], method)
        if f is not None:
            ok = np.isfinite(vals)
            z[pos[ok]] = f(vals[ok])
            fns[key] = f
    return z, fns


def _esp(m, by, fit, spei3_fns, drought_z=-1.0):
    """Ensemble forecast of SPEI-3 at leads 1-3 (ensemble streamflow prediction style).

    Months of the target window already observed at t are kept; each training year supplies one plausible sequence
    for the months still to come. Every member is standardised with the target month's SPEI-3 distribution.
    Adds spei3_cond{h} (plug-in of the mean future balance), spei3_esp{h} (ensemble mean) and p_drought{h}.
    """
    month = m.date.dt.month
    fit_end = m.date[fit].max()
    for h in ESP_LEADS:
        known = sum((by.balance.shift(j) for j in range(0, 3 - h)), start=pd.Series(0.0, index=m.index)).to_numpy(float)
        # sum of the next h months' balance, attached to the first of those months; training-period sequences only
        fwd = by.balance.transform(lambda s: s[::-1].rolling(h).sum()[::-1])
        ok_hist = fit & (m.date + pd.DateOffset(months=h - 1) <= fit_end).to_numpy() & fwd.notna().to_numpy()
        hist = {k: g.to_numpy(float) for k, g in fwd[ok_hist].groupby([m.district[ok_hist], month[ok_hist]])}
        first = (month % 12) + 1  # calendar month t+1
        tgt = (month + h - 1) % 12 + 1  # calendar month t+h
        cond, mean, prob = (np.full(len(m), np.nan) for _ in range(3))
        for (dist, fm, tm), pos in pd.Series(np.arange(len(m))).groupby([m.district, first, tgt]).groups.items():
            pos = np.asarray(pos)
            f, ens = spei3_fns.get((dist, tm)), hist.get((dist, fm))
            kn = known[pos]
            ok = np.isfinite(kn)
            if f is None or ens is None or len(ens) < 5 or not ok.any():
                continue
            p = pos[ok]
            z = f((kn[ok][:, None] + ens[None, :]).ravel()).reshape(len(p), len(ens))
            cond[p], mean[p], prob[p] = f(kn[ok] + ens.mean()), z.mean(axis=1), (z < drought_z).mean(axis=1)
        m[f"spei3_cond{h}"], m[f"spei3_esp{h}"], m[f"p_drought{h}"] = cond, mean, prob


def add_indices(monthly, fit_until=None):
    """Adds PET, SPI and SPEI (1, 3, 6 months), conditional SPEI-3 for leads 1-2, and per-district anomalies.

    Distributions are fitted on dates before `fit_until` (all dates if None). Rows must be gap-free monthly series.
    """
    m = monthly.sort_values(["district", "date"]).reset_index(drop=True)
    fit = np.ones(len(m), bool) if fit_until is None else (m.date < pd.Timestamp(fit_until)).to_numpy()
    month = m.date.dt.month
    keys = [m.district, month]
    m["pet_used"] = pet(m, fit)
    m["balance"] = m.precip_mm - m.pet_used
    by = m.groupby("district")
    for k in (1, 3, 6):
        for col, method in (("precip_mm", "spi"), ("balance", "spei")):
            acc = by[col].transform(lambda s: s.rolling(k).sum()).to_numpy(float)
            m[f"{method}{k}"], fns = _standardise(keys, acc, fit, method)
            if method == "spei" and k == 3:
                spei3_fns = fns

    _esp(m, by, fit, spei3_fns)

    for col, name in ANOMALY_COLS.items():
        if col in m:
            g = m[fit].groupby(["district", month[fit]])[col]
            key = pd.MultiIndex.from_arrays([m.district, month])
            mu, sd = g.mean().reindex(key).to_numpy(), g.std().reindex(key).to_numpy()
            m[name] = (m[col] - mu) / np.where(sd > 0, sd, np.nan)
    return m


def category(z):
    return "extreme" if z <= -2 else "severe" if z <= -1.5 else "moderate" if z <= -1 else "normal"
