"""Training and rolling-origin evaluation.

For each test year Y: indices and anomalies are fitted on data before June of Y-1, models are trained on rows whose
target falls before Y, and predictions are scored on Y. Metrics are pooled over all test years. The served models are
then refitted on all data.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import f1_score, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA, FIRST_TEST, MODELS
from .explain import drought_reasons, yield_reasons
from .features import LEADS, drought_feats, drought_table, season_table, yield_feats
from .indices import add_indices, category
from .synth import synth

REQUIRED = ["district", "date", "precip_mm", "tmean_c"]
OPTIONAL = ["pet_mm", "ndvi", "soil_moisture", "tmax_c", "tmin_c", "lat", "heavy_rain_days", "dry_days", "hot_days"]
Y_COLS = ["district", "year", "crop", "yield_kg_ha"]
DROUGHT_Z = -1.0
CROPS = ("soybean", "wheat")
DROUGHT_KINDS, DROUGHT_MAIN = ("esp", "ridge", "gbm", "ensemble"), "esp"
# Yield candidates: trend window (years) x model. "trend" = trend only, no climate adjustment.
TREND_WINDOWS = (10, 15)
YIELD_KINDS = ("trend", "ridge", "ensemble")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------- models ----------

class Ensemble:
    """Ridge regression (extrapolates, stable), shallow gradient boosting (non-linear, handles gaps), or their mean."""

    def __init__(self, kind="ensemble"):
        self.kind = kind

    def fit(self, x, y):
        self.ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30))).fit(x.fillna(0), y)
        if self.kind != "ridge":
            self.gbm = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03, max_iter=200, min_samples_leaf=40,
                                                     l2_regularization=5.0, random_state=0).fit(x, y)
        return self

    def predict(self, x):
        r = self.ridge.predict(x.fillna(0))
        if self.kind == "ridge":
            return r
        g = self.gbm.predict(x)
        return g if self.kind == "gbm" else (r + g) / 2

    def prob(self, x):
        """P(drought) assuming Gaussian forecast errors with the (inflated) training residual spread."""
        return drought_prob(self.predict(x), self.sigma)


class AnomalyModel:
    """Yield deviation from trend explained by climate only: the mean training deviation is removed, so a past run of
    years above or below trend (e.g. a structural shift) cannot leak in as a constant bias."""

    def __init__(self, kind, feats):
        self.kind, self.feats = kind, feats

    def fit(self, t):
        if self.kind == "trend" or not self.feats:
            return self
        dev = t.dev.clip(-0.8, 1.5)
        self.mdl = Ensemble(self.kind).fit(t[self.feats], dev - dev.mean())
        self.offset = float(np.mean(self.mdl.predict(t[self.feats])))
        return self

    def predict(self, t):
        if self.kind == "trend" or not self.feats:
            return t.trend.to_numpy()
        return t.trend.to_numpy() * (1 + self.mdl.predict(t[self.feats]) - self.offset)


# ---------- data ----------

def load(data_dir):
    """Real CSVs in data/raw if present, otherwise synthetic demo data (clearly flagged in metrics)."""
    raw = Path(data_dir) / "raw"
    mp, yp = raw / "district_monthly.csv", raw / "yield.csv"
    if mp.exists() and yp.exists():
        m, y = pd.read_csv(mp, parse_dates=["date"]), pd.read_csv(yp)
        for df, cols in ((m, REQUIRED), (y, Y_COLS)):
            if set(cols) - set(df.columns):
                raise ValueError(f"Missing columns: {sorted(set(cols) - set(df.columns))}")
        return m[REQUIRED + [c for c in OPTIONAL if c in m]], y[Y_COLS], "real"
    m, y = synth()
    out = Path(data_dir) / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "district_monthly.csv", index=False)
    y.to_csv(out / "yield.csv", index=False)
    return m, y, "synthetic"


def first_test_year(m, first_test=None):
    y0, y1 = m.date.dt.year.min(), m.date.dt.year.max()
    return int(first_test or max(y0 + 9, y1 - 9))  # at least ~8 years to fit indices, at most 10 test years


# ---------- drought ----------

def drought_prob(pred, sigma):
    return stats.norm.cdf((DROUGHT_Z - pred) / sigma)


def best_threshold(obs, prob):
    """Probability cut-off that maximises drought F1 on training rows."""
    grid = np.linspace(0.1, 0.7, 25)
    f1s = [f1_score(obs < DROUGHT_Z, prob >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


class ESP:
    """Ensemble drought forecast from indices.add_indices: observed months + historical sequences for the rest.
    Nothing is learned except the probability cut-off for raising a drought flag."""

    def __init__(self, h):
        self.h = h

    def fit(self, tr):
        self.threshold = best_threshold(tr.target, tr[f"p_drought{self.h}"])
        return self

    def predict(self, x):
        return x[f"spei3_esp{self.h}"].to_numpy()

    def prob(self, x):
        return x[f"p_drought{self.h}"].to_numpy()


def fit_drought(tr, feats, kind, h=1):
    if kind == "esp":
        return ESP(h).fit(tr)
    mdl = Ensemble(kind).fit(tr[feats], tr.target)
    mdl.sigma = float(np.std(tr.target - mdl.predict(tr[feats]))) * 1.15  # in-sample residuals understate error
    mdl.threshold = best_threshold(tr.target, mdl.prob(tr[feats]))
    return mdl


def drought_split(dt, h, year):
    feats = drought_feats(h, dt.columns)
    ok = dt.dropna(subset=["target", "spei3", f"spei3_esp{h}"])
    tr = ok[ok.target_date < pd.Timestamp(f"{year}-01-01")]
    te = ok[ok.target_date.dt.year == year]
    return feats, tr, te


def drought_scores(df, kind):
    obs, pred, prob = df.target.to_numpy(), df[f"pred_{kind}"].to_numpy(), df[f"prob_{kind}"].to_numpy()
    yes = obs < DROUGHT_Z
    base = df.base_rate.to_numpy()
    brier, brier_ref = np.mean((prob - yes) ** 2), np.mean((base - yes) ** 2)
    return {"rmse": rmse(obs, pred), "mae": float(np.mean(np.abs(obs - pred))), "r2": float(r2_score(obs, pred)),
            "f1": float(f1_score(yes, df[f"flag_{kind}"], zero_division=0)),
            "precision": float(precision_score(yes, df[f"flag_{kind}"], zero_division=0)),
            "recall": float(recall_score(yes, df[f"flag_{kind}"], zero_division=0)),
            "roc_auc": float(roc_auc_score(yes, prob)) if 0 < yes.sum() < len(yes) else None,
            "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else None}


def _drought_preds(tr, te, feats, kind, h):
    mdl = fit_drought(tr, feats, kind, h)
    x = te if kind == "esp" else te[feats]
    prob = mdl.prob(x)
    return {"pred": mdl.predict(x), "prob": prob, "flag": prob >= mdl.threshold}


# ---------- yield ----------

def walk_forward_trend(yc, window):
    """Trend for each district and year t from a linear fit to years [t-window, t-1] only, as at forecast time.
    Also returns dev = yield / trend - 1 for years with an observed yield."""
    rows = []
    for d, g in yc.groupby("district"):
        yy, vv = g.year.to_numpy(), g.yield_kg_ha.to_numpy(float)
        for t in range(int(yy.min()) + 5, int(yy.max()) + 2):
            k = (yy < t) & (yy >= t - window)
            if k.sum() >= 5:
                tr = np.polyval(np.polyfit(yy[k], vv[k], 1), t)
                rows.append((d, t, max(tr, 0.3 * vv[k].mean())))  # a falling trend must not reach ~0
    tt = pd.DataFrame(rows, columns=["district", "year", "trend"])
    tt = tt.merge(yc[["district", "year", "yield_kg_ha"]], on=["district", "year"], how="left")
    tt["dev"] = tt.yield_kg_ha / tt.trend - 1
    return tt


def yield_table(mi, y, crop, window):
    st = season_table(mi, crop)
    return st.merge(walk_forward_trend(y[y.crop == crop], window), on=["district", "year"])


def yield_scores(t, pred="predicted"):
    out = {"rmse": rmse(t.yield_kg_ha, t[pred]), "rmse_trend": rmse(t.yield_kg_ha, t.trend),
           "r2": float(r2_score(t.yield_kg_ha, t[pred])), "n_test": len(t),
           "mape": float(np.mean(np.abs(t[pred] / t.yield_kg_ha - 1)))}
    out["skill"] = 1 - out["rmse"] / out["rmse_trend"]
    return out


def _cands():
    return [(w, k) for w in TREND_WINDOWS for k in YIELD_KINDS]


# ---------- pipeline ----------

def run(data_dir=DATA, model_dir=MODELS, first_test=FIRST_TEST):
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    m, y, src = load(data_dir)
    y0 = first_test_year(m, first_test)
    years = list(range(y0, m.date.dt.year.max() + 1))

    d_out, y_out = {h: [] for h in LEADS}, {(c, w): [] for c in CROPS for w in TREND_WINDOWS}
    for year in years:
        mi = add_indices(m, fit_until=f"{year - 1}-06-01")
        for h in LEADS:
            dt = drought_table(mi, h)
            feats, tr, te = drought_split(dt, h, year)
            if te.empty or tr.empty:
                continue
            preds = {f"{k}_{kind}": v for kind in DROUGHT_KINDS for k, v in _drought_preds(tr, te, feats, kind, h).items()}
            rain_after = dt.groupby("district").spi1.shift(-h).loc[te.index] if h == 1 else np.nan
            te = te[["district", "date", "target_date", "target", "spei3", f"spei3_cond{h}"]].assign(
                base_rate=float(np.mean(tr.target < DROUGHT_Z)), year=year, rain_after=rain_after, **preds)
            d_out[h].append(te)
        for crop in CROPS:
            for w in TREND_WINDOWS:
                st = yield_table(mi, y, crop, w)
                trn = st[st.year < year].dropna(subset=["dev"])
                tst = st[st.year == year].dropna(subset=["yield_kg_ha"]).copy()
                if tst.empty or len(trn) < 30:
                    continue
                for kind in YIELD_KINDS:
                    tst[f"pred_{kind}"] = AnomalyModel(kind, yield_feats(crop, trn)).fit(trn).predict(tst)
                y_out[(crop, w)].append(tst)

    metrics = {"data_source": src, "evaluation": "rolling-origin backtest, one fold per test year",
               "test_years": years, "drought_model": DROUGHT_MAIN, "drought": {}, "yield": {}}

    # ----- drought metrics -----
    leads, backtest = {}, None
    for h in LEADS:
        df = pd.concat(d_out[h])
        persist = df.assign(pred_persist=df.spei3, prob_persist=(df.spei3 < DROUGHT_Z).astype(float),
                            flag_persist=df.spei3 < DROUGHT_Z)
        res = {"n_test": len(df), "persistence": drought_scores(persist, "persist"),
               "climatology_rmse": rmse(df.target, 0.0), "conditional_mean_rmse": rmse(df.target, df[f"spei3_cond{h}"]),
               "models": {kind: drought_scores(df, kind) for kind in DROUGHT_KINDS}}
        res["skill_vs_persistence"] = 1 - res["models"][DROUGHT_MAIN]["rmse"] / res["persistence"]["rmse"]
        res["skill_vs_climatology"] = 1 - res["models"][DROUGHT_MAIN]["rmse"] / res["climatology_rmse"]
        res["by_year_rmse"] = {int(yr): {"model": rmse(g.target, g[f"pred_{DROUGHT_MAIN}"]),
                                         "persistence": rmse(g.target, g.spei3)} for yr, g in df.groupby("year")}
        leads[str(h)] = res
        if h == 1:
            backtest = df.assign(pred=df[f"pred_{DROUGHT_MAIN}"], prob=df[f"prob_{DROUGHT_MAIN}"])
            backtest["reason"] = drought_reasons(backtest)
    l1 = leads["1"]["models"][DROUGHT_MAIN]
    metrics["drought"] = {"rmse": l1["rmse"], "rmse_persistence": leads["1"]["persistence"]["rmse"],
                          "mae": l1["mae"], "r2": l1["r2"], "f1_drought": l1["f1"],
                          "f1_persistence": leads["1"]["persistence"]["f1"], "roc_auc": l1["roc_auc"],
                          "brier_skill": l1["brier_skill"], "n_test": leads["1"]["n_test"], "leads": leads}

    # ----- yield: pick each crop's model by backtest RMSE -----
    tables, chosen = [], {}
    for crop in CROPS:
        cands = {(w, k): pd.concat(y_out[(crop, w)]) for w, k in _cands() if y_out[(crop, w)]}
        if not cands:
            continue
        scores = {f"trend{w}y_{k}": yield_scores(t, f"pred_{k}") for (w, k), t in cands.items()}
        (w, k) = min(cands, key=lambda c: rmse(cands[c].yield_kg_ha, cands[c][f"pred_{c[1]}"]))
        chosen[crop] = (w, k)
        t = cands[(w, k)].assign(predicted=lambda x: x[f"pred_{k}"])
        res = yield_scores(t)
        res.update({"model": f"trend{w}y_{k}", "selected_by": "lowest backtest RMSE among candidates",
                    "candidates": scores,
                    "by_year": {int(yr): {"rmse": rmse(g.yield_kg_ha, g.predicted),
                                          "rmse_trend": rmse(g.yield_kg_ha, g.trend)} for yr, g in t.groupby("year")}})
        t = yield_reasons(t, crop)
        res["large_misses"] = int((t.deviation_pct.abs() > 20).sum())
        res["large_misses_explained"] = int(((t.deviation_pct.abs() > 20) & (t.reason != "")).sum())
        metrics["yield"][crop] = res
        tables.append(t.assign(crop=crop, split="test"))

    # ----- final models on all data: live forecast + in-sample part of the yield chart -----
    mi = add_indices(m)
    last = mi.sort_values("date").groupby("district").tail(1).dropna(subset=["spei3"]).reset_index(drop=True)
    fc = pd.DataFrame({"district": last.district, "as_of": last.date.dt.strftime("%Y-%m"), "spei3_now": last.spei3.round(3)})
    drought_models = {}
    for h in LEADS:
        dt = drought_table(mi, h)
        ok = dt.dropna(subset=["target", "spei3", f"spei3_esp{h}"])
        mdl = drought_models[h] = fit_drought(ok, drought_feats(h, dt.columns), DROUGHT_MAIN, h)
        fc[f"spei3_lead{h}"] = np.round(mdl.predict(last), 3)
        fc[f"p_drought_lead{h}"] = np.round(mdl.prob(last), 3)
        fc[f"drought_flag_lead{h}"] = mdl.prob(last) >= mdl.threshold
    fc["spei3_next"] = fc.spei3_lead1
    fc = fc.dropna(subset=["spei3_next"])
    fc["category"] = [category(v) for v in fc.spei3_next]

    yield_models = {}
    for crop, (w, k) in chosen.items():
        st = yield_table(mi, y, crop, w)
        trn = st.dropna(subset=["dev"])
        mdl = yield_models[crop] = AnomalyModel(k, yield_feats(crop, trn)).fit(trn)
        fit = trn[trn.year < y0].assign(predicted=lambda x: mdl.predict(x))
        tables.append(yield_reasons(fit, crop).assign(crop=crop, split="train"))

    cols = ["district", "year", "crop", "yield_kg_ha", "predicted", "trend", "split", "deviation_pct", "reason"]
    proc = data_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    mi.to_csv(proc / "monthly_indices.csv", index=False)
    pd.concat(tables)[cols].sort_values(["crop", "district", "year"]).to_csv(proc / "yield_predictions.csv", index=False)
    backtest.assign(date=backtest.date.dt.strftime("%Y-%m"), target_date=backtest.target_date.dt.strftime("%Y-%m"))[
        ["district", "date", "target_date", "target", "pred", "prob", "spei3", "reason"]].rename(
        columns={"date": "issued", "target_date": "month", "target": "spei3_observed", "pred": "spei3_forecast",
                 "prob": "p_drought", "spei3": "spei3_at_issue"}).round(3).to_csv(proc / "drought_backtest.csv", index=False)
    fc.to_csv(proc / "forecast.csv", index=False)
    joblib.dump({"drought": drought_models, "yield": yield_models, "yield_choice": chosen}, model_dir / "models.joblib")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
