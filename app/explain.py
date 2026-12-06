"""Plain-language reasons for large prediction misses, from the climate anomalies that actually occurred.

A reason is attached only when an anomaly was observed that pushes yield (or SPEI) in the same direction as the miss.
If nothing stands out, the reason is left empty: the miss is then unexplained by the data we have.
"""
import numpy as np

YIELD_MISS = 0.20  # |actual / predicted - 1| above this counts as a large miss
STATEWIDE = 0.15  # median miss across districts above this = a statewide shift
DROUGHT_MISS = 1.0  # |observed - forecast SPEI-3| above this counts as a large miss

# (feature, threshold, direction it pushes yield, text). Negative threshold: fires when value <= threshold.
YIELD_RULES = {
    "soybean": [
        ("spi1_jun", -1.0, -1, "dry sowing period (June rain {v:+.1f} sd)"),
        ("spi1_jul", -1.0, -1, "dry July during establishment (rain {v:+.1f} sd)"),
        ("spi1_aug", -1.0, -1, "dry spell at flowering (August rain {v:+.1f} sd)"),
        ("spi1_sep", -1.0, -1, "dry spell at pod filling (September rain {v:+.1f} sd)"),
        ("spi1_jun", 1.5, -1, "very wet June (rain {v:+.1f} sd): delayed sowing/waterlogging risk"),
        ("spi1_jul", 1.5, -1, "very wet July (rain {v:+.1f} sd): waterlogging risk"),
        ("spi3_aug", 1.5, -1, "very wet monsoon June-August (rain {v:+.1f} sd): waterlogging/disease risk"),
        ("spi1_aug", 1.5, -1, "excess rain at flowering (August rain {v:+.1f} sd): waterlogging/disease risk"),
        ("spi1_sep", 1.5, -1, "excess rain at pod filling/harvest (September rain {v:+.1f} sd)"),
        ("spei3_sep", -1.0, -1, "seasonal water deficit (SPEI-3 in September {v:+.1f})"),
        ("ndvi_sep", -1.5, -1, "poor crop greenness in September (NDVI {v:+.1f} sd)"),
        ("tmean_augsep", 1.5, -1, "unusually hot August-September ({v:+.1f} sd)"),
        ("spei3_sep", 1.0, 1, "favourable seasonal water balance (SPEI-3 in September {v:+.1f})"),
        ("ndvi_sep", 1.5, 1, "unusually green crop in September (NDVI {v:+.1f} sd)"),
    ],
    "wheat": [
        ("spi3_sep_prev", -1.0, -1, "weak preceding monsoon (Jul-Sep rain {v:+.1f} sd): less water for irrigation"),
        ("tmean_feb", 1.5, -1, "heat in February during grain filling ({v:+.1f} sd)"),
        ("tmean_mar", 1.5, -1, "heat in March during grain filling ({v:+.1f} sd)"),
        ("tmax_febmar", 1.5, -1, "hot afternoons in February-March during grain filling (max temperature {v:+.1f} sd)"),
        ("spi1_mar", 2.0, -1, "unseasonal March rain at harvest ({v:+.1f} sd): lodging/hail risk"),
        ("ndvi_feb", -1.5, -1, "poor crop greenness in February (NDVI {v:+.1f} sd)"),
        ("spi3_sep_prev", 1.0, 1, "strong preceding monsoon (Jul-Sep rain {v:+.1f} sd): ample irrigation water"),
        ("ndvi_feb", 1.5, 1, "unusually green crop in February (NDVI {v:+.1f} sd)"),
        ("tmean_mar", -1.5, 1, "cool March, good for grain filling ({v:+.1f} sd)"),
    ],
}


def _fires(v, thr):
    return np.isfinite(v) and (v <= thr if thr < 0 else v >= thr)


def yield_reasons(t, crop):
    """Adds deviation_pct and reason columns to backtest rows (district, year, yield_kg_ha, predicted + features)."""
    t = t.copy()
    dev = t.yield_kg_ha / t.predicted - 1
    t["deviation_pct"] = (100 * dev).round(1)
    state = dev.groupby(t.year).median()
    reasons = []
    for i, row in t.iterrows():
        d = dev.loc[i]
        if not abs(d) > YIELD_MISS:
            reasons.append("")
            continue
        sign = int(np.sign(d))
        found = [txt.format(v=row[f]) for f, thr, eff, txt in YIELD_RULES[crop]
                 if f in row and eff == sign and _fires(row[f], thr)]
        s = state.loc[row.year]
        if abs(s) > STATEWIDE and np.sign(s) == sign:
            found.append(f"statewide shift: the median district was {100 * s:+.0f}% vs prediction this year"
                         + ("" if found else ", with no matching climate anomaly (likely a non-climate driver such as"
                            " irrigation, prices, varieties, pests or reporting)"))
        reasons.append("; ".join(found))
    t["reason"] = reasons
    return t


def drought_reasons(df):
    """Reasons for large SPEI-3 forecast misses: what the unobserved months' rain actually did."""
    out = []
    for obs, pred, rain in zip(df.target, df.pred, df.rain_after):
        if not abs(obs - pred) > DROUGHT_MISS or not np.isfinite(rain):
            out.append("")
        elif obs < pred and rain <= -1:
            out.append(f"rain in the forecast period was far below normal (SPI {rain:+.1f})")
        elif obs > pred and rain >= 1:
            out.append(f"rain in the forecast period was far above normal (SPI {rain:+.1f})")
        else:
            out.append("")
    return out
