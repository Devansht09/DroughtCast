import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .config import DATA, FIRST_TEST, MODELS, ROOT
from .train import run


def create_app(data_dir=DATA, model_dir=MODELS):
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    if not ((model_dir / "metrics.json").exists() and (data_dir / "processed" / "forecast.csv").exists()):
        run(data_dir, model_dir, FIRST_TEST)
    proc = data_dir / "processed"
    metrics = json.loads((model_dir / "metrics.json").read_text())
    monthly = pd.read_csv(proc / "monthly_indices.csv", parse_dates=["date"])
    yields = pd.read_csv(proc / "yield_predictions.csv")
    yields["reason"] = yields["reason"].fillna("")
    forecast = pd.read_csv(proc / "forecast.csv")
    bt_path = proc / "drought_backtest.csv"
    backtest = pd.read_csv(bt_path) if bt_path.exists() else pd.DataFrame(columns=["district"])
    if "reason" in backtest:
        backtest["reason"] = backtest["reason"].fillna("")

    def records(df):
        """JSON-safe records (NaN -> null)."""
        return df.astype(object).where(pd.notna(df), None).to_dict("records")
    app = FastAPI(title="DroughtCast API")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "data_source": metrics["data_source"]}

    @app.get("/api/metrics")
    def get_metrics():
        return metrics

    @app.get("/api/districts")
    def districts():
        return sorted(monthly.district.unique().tolist())

    @app.get("/api/drought/forecast")
    def get_forecast():
        return records(forecast)

    @app.get("/api/drought/history/{district}")
    def history(district: str, months: int = 60):
        g = monthly[monthly.district == district].dropna(subset=["spei3"]).tail(max(1, min(months, 600)))
        if g.empty:
            raise HTTPException(404, "Unknown district")
        return [{"date": d.strftime("%Y-%m"), "spei3": round(float(v), 3)} for d, v in zip(g.date, g.spei3)]

    @app.get("/api/yield/{crop}/{district}")
    def get_yield(crop: str, district: str):
        g = yields[(yields.crop == crop) & (yields.district == district)].sort_values("year")
        if g.empty:
            raise HTTPException(404, "No data for this crop and district")
        return records(g[["year", "yield_kg_ha", "predicted", "trend", "split", "deviation_pct", "reason"]].round(1))

    @app.get("/api/drought/backtest/{district}")
    def get_backtest(district: str):
        """Out-of-sample next-month forecasts vs what happened, with a reason for large misses where one is known."""
        g = backtest[backtest.district == district]
        if g.empty:
            raise HTTPException(404, "No backtest for this district")
        return records(g.drop(columns="district"))

    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="ui")
    return app
