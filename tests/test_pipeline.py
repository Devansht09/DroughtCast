import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.api import create_app
from app.explain import yield_reasons
from app.indices import add_indices, category
from app.synth import synth


def test_indices_are_standardised():
    m, _ = synth(n_districts=4)
    z = add_indices(m).dropna(subset=["spei3", "spi3"])
    assert abs(z.spei3.mean()) < 0.2 and 0.8 < z.spei3.std() < 1.2
    assert abs(z.spi3.mean()) < 0.2 and 0.8 < z.spi3.std() < 1.2


def test_indices_do_not_use_data_after_fit_until():
    m, _ = synth(n_districts=3)
    cut = pd.Timestamp("2011-01-01")
    changed = m.copy()
    changed.loc[changed.date >= cut, "precip_mm"] *= 3  # alter only the "future"
    a, b = add_indices(m, fit_until=cut), add_indices(changed, fit_until=cut)
    before = a.date < cut - pd.DateOffset(months=3)  # SPEI-3 conditional/ESP columns look 3 months ahead
    for col in ("spi3", "spei3", "spei6", "ndvi_z"):
        assert np.allclose(a.loc[before, col], b.loc[before, col], equal_nan=True), col


def test_category():
    assert category(-2.1) == "extreme" and category(-1.6) == "severe" and category(-1.2) == "moderate" and category(0.3) == "normal"


def test_yield_reasons_only_when_supported():
    t = pd.DataFrame({"district": ["A", "B", "C", "D"], "year": [2015, 2015, 2016, 2016],
                      "yield_kg_ha": [500, 1000, 1000, 1000], "predicted": [1000, 1050, 1000, 1000],
                      "spei3_sep": [-1.7, 0.0, 0.0, 0.0], "spi1_jun": [0.0] * 4, "spi1_jul": [0.0] * 4,
                      "spi1_aug": [0.0] * 4, "spi1_sep": [0.0] * 4})
    r = yield_reasons(t, "soybean")
    assert "water deficit" in r.reason[0]  # big miss with a matching drought signal
    assert r.reason[1] == ""  # small miss: no reason needed
    t2 = t.assign(spei3_sep=0.0)
    assert "water deficit" not in yield_reasons(t2, "soybean").reason[0]  # no anomaly: nothing invented


def test_post_1966_districts_merge_into_parent():
    spec = importlib.util.spec_from_file_location("prep", Path(__file__).parents[1] / "scripts" / "prepare_real_data.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    d = pd.DataFrame({"district": ["Shahdol", "Anuppur", "Umaria", "Rewa"], "date": pd.Timestamp("2005-07-01"),
                      "precip_mm": [100.0, 200.0, 300.0, 50.0], "tmean_c": [25.0] * 4})
    out = prep.to_parent(d).set_index("key")
    assert set(out.index) == {"shahdol", "rewa"} and out.loc["shahdol", "precip_mm"] == 200.0


def test_pipeline_and_api(tmp_path):
    c = TestClient(create_app(tmp_path, tmp_path / "models"))
    mt = c.get("/api/metrics").json()
    d = mt["drought"]
    assert mt["data_source"] == "synthetic" and d["rmse"] < d["rmse_persistence"]
    assert set(mt["yield"]) == {"soybean", "wheat"} and all(v["skill"] >= 0 for v in mt["yield"].values())
    ds = c.get("/api/districts").json()
    fc = c.get("/api/drought/forecast").json()
    assert len(fc) == len(ds) and 0 <= fc[0]["p_drought_lead1"] <= 1
    assert len(c.get(f"/api/drought/history/{ds[0]}?months=24").json()) == 24
    y = c.get(f"/api/yield/wheat/{ds[0]}").json()
    assert y[0]["split"] in ("train", "test") and "reason" in y[0] and "deviation_pct" in y[0]
    assert "reason" in c.get(f"/api/drought/backtest/{ds[0]}").json()[0]
    assert c.get("/api/drought/history/nope").status_code == 404
    assert c.get("/").status_code == 200
