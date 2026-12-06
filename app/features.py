"""Feature tables for the drought forecast (leads 1-3 months) and for crop-yield anomalies."""
import numpy as np
import pandas as pd

LEADS = (1, 2, 3)

# ---------- drought ----------

_CORE = ["spei1", "spei3", "spei6", "spi1", "spi3", "spi6", "spei3_l1", "spei3_l2", "spei1_l1", "spei1_l2",
         "ndvi_z", "sm_z", "tmean_z", "sm_z_l1", "ndvi_z_l1", "m_sin", "m_cos"]


def drought_feats(h, cols=()):
    """Features for lead h. Month interactions let a linear model learn how persistence changes through the year."""
    cond = [f"spei3_cond{h}"] if h in (1, 2) else []
    inter = [f"{c}_x_m{mo}" for c in ["spei3"] + cond for mo in range(1, 13)]
    return [c for c in _CORE if c in cols or not cols] + cond + inter


def drought_table(m, h=1):
    """One row per district and month t; target = SPEI-3 at month t + h (same district)."""
    d = m.sort_values(["district", "date"]).copy()
    g = d.groupby("district")
    for c, k in (("spei3", 1), ("spei3", 2), ("spei1", 1), ("spei1", 2), ("sm_z", 1), ("ndvi_z", 1)):
        if c in d:
            d[f"{c}_l{k}"] = g[c].shift(k)
    tm = (d.date.dt.month + h - 1) % 12 + 1  # calendar month being forecast
    d["m_sin"], d["m_cos"] = np.sin(2 * np.pi * tm / 12), np.cos(2 * np.pi * tm / 12)
    for c in ["spei3"] + ([f"spei3_cond{h}"] if h in (1, 2) else []):
        for mo in range(1, 13):
            d[f"{c}_x_m{mo}"] = np.where(tm == mo, d[c], 0.0)
    d["target"] = g["spei3"].shift(-h)
    d["target_date"] = d.date + pd.DateOffset(months=h)
    return d


# ---------- yield ----------
# (year offset, month) relative to the harvest year. Soybean: sown Jun-Jul, flowers Aug, fills pods Sep, harvested Oct.
# Wheat: monsoon recharge Jun-Sep of the previous year, sown Nov, grows Dec-Jan, grain filling Feb-Mar.
CROP_SPEC = {
    "soybean": {
        "spi1_jun": ("spi1", [(0, 6)]), "spi1_jul": ("spi1", [(0, 7)]),
        "spi1_aug": ("spi1", [(0, 8)]), "spi1_sep": ("spi1", [(0, 9)]),
        "spei3_sep": ("spei3", [(0, 9)]), "spi3_aug": ("spi3", [(0, 8)]), "spei1_aug": ("spei1", [(0, 8)]), "spei1_sep": ("spei1", [(0, 9)]),
        "ndvi_aug": ("ndvi_z", [(0, 8)]), "ndvi_sep": ("ndvi_z", [(0, 9)]),
        "sm_jul": ("sm_z", [(0, 7)]), "sm_sep": ("sm_z", [(0, 9)]),
        "tmean_augsep": ("tmean_z", [(0, 8), (0, 9)]),
        "heavy_rain_augsep": ("heavy_rain_days", [(0, 8), (0, 9)]), "dry_days_julsep": ("dry_days", [(0, 7), (0, 8), (0, 9)]),
    },
    "wheat": {
        "spei6_oct_prev": ("spei6", [(-1, 10)]), "spi3_sep_prev": ("spi3", [(-1, 9)]),
        "sm_nov": ("sm_z", [(-1, 11)]), "spi3_feb": ("spi3", [(0, 2)]), "spei6_feb": ("spei6", [(0, 2)]),
        "ndvi_jan": ("ndvi_z", [(0, 1)]), "ndvi_feb": ("ndvi_z", [(0, 2)]),
        "tmean_feb": ("tmean_z", [(0, 2)]), "tmean_mar": ("tmean_z", [(0, 3)]),
        "tmax_febmar": ("tmax_z", [(0, 2), (0, 3)]), "hot_days_febmar": ("hot_days", [(0, 2), (0, 3)]),
        "spi1_mar": ("spi1", [(0, 3)]),
    },
}
# Small, physically motivated sets used by the yield model. Larger sets overfit in rolling backtests
# (only ~37 districts x ~15 years); the full CROP_SPEC set is still computed for explanations.
# The daily-based extras (heavy_rain_augsep, dry_days_julsep, tmax_febmar, hot_days_febmar) were tested with the
# 1981-2017 export and made every backtest slightly worse, so they are used for explanations only.
YIELD_FEATS = {
    "soybean": ["spi1_jun", "spi1_sep", "spei1_sep", "sm_sep", "ndvi_sep", "wet_excess", "dry_months"],
    "wheat": ["spi3_sep_prev", "spei6_oct_prev", "ndvi_jan", "ndvi_feb", "tmean_mar", "tmean_feb"],
}
# Derived soybean features: excess rain at flowering/pod-fill (2013 failure) and number of dry months.
DERIVED = {"soybean": ("wet_excess", "dry_months")}
LAST_MONTH = {"soybean": (0, 9), "wheat": (0, 3)}  # season data is complete once this month is observed


def yield_feats(crop, table):
    """The crop's model features that exist (and are not all missing) in this table."""
    return [n for n in YIELD_FEATS[crop] if n in table and table[n].notna().any()]


def season_table(m, crop):
    """One row per district and harvest year with stage-wise climate features for the crop."""
    d = m.assign(year=m.date.dt.year, month=m.date.dt.month)
    out = None
    for name, (col, months) in CROP_SPEC[crop].items():
        if col not in d:
            continue
        parts = []
        for off, mo in months:
            s = d[d.month == mo][["district", "year", col]].copy()
            s["year"] -= off  # value from harvest year + off belongs to harvest year
            parts.append(s.set_index(["district", "year"])[col])
        v = pd.concat(parts, axis=1).mean(axis=1, skipna=False).rename(name)
        out = v.to_frame() if out is None else out.join(v, how="outer")
    if crop == "soybean":
        out["wet_excess"] = out[["spi1_aug", "spi1_sep"]].clip(lower=0).sum(axis=1, min_count=2)
        out["dry_months"] = (out[["spi1_jul", "spi1_aug", "spi1_sep"]] < -1).sum(axis=1).where(out.spi1_sep.notna())
    off, mo = LAST_MONTH[crop]
    done = d[d.month == mo][["district", "year"]].assign(year=lambda x: x.year - off)
    out = out.reset_index().merge(done, on=["district", "year"])
    core = "spei3_sep" if crop == "soybean" else "spei6_feb"
    return out.dropna(subset=[core]).reset_index(drop=True)
