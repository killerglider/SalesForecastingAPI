"""
FastAPI service for the forecasting system.

Endpoints:
  GET  /health          -> liveness check
  GET  /states          -> list of states with available models
  POST /forecast        -> forecast next N weeks for a state
  GET  /metrics/{state} -> validation metrics (all models) for a state
  GET  /                -> redirects to /docs
"""
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import load_raw, get_state_series

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
REGISTRY_PATH = ARTIFACTS / "registry.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("api")

app = FastAPI(
    title="Sales Forecasting API",
    description="Forecast next N weeks of beverage sales per US state. "
                "Selects the best model per state from {ARIMA, Prophet, XGBoost, LSTM}.",
    version="1.0.0",
)


# -------- in-memory cache loaded at startup --------
class _State:
    registry: dict = {}
    models: dict = {}
    raw_df: Optional[pd.DataFrame] = None


@app.on_event("startup")
def _load():
    if not REGISTRY_PATH.exists():
        log.warning(f"No registry found at {REGISTRY_PATH}. Run trainer first.")
        return
    with open(REGISTRY_PATH) as f:
        _State.registry = json.load(f)
    for state, info in _State.registry.items():
        try:
            # Resolve artifact path relative to this file's location, not the
            # absolute path stored in registry.json (which was set at training time
            # and may not exist on a different machine).
            stored_path = Path(info["artifact_path"])
            local_path = ARTIFACTS / stored_path.name
            _State.models[state] = joblib.load(local_path)
        except Exception as e:
            log.error(f"Could not load model for {state}: {e}")
    try:
        _State.raw_df = load_raw()
    except Exception as e:
        log.error(f"Could not load raw data: {e}")
    log.info(f"Loaded {len(_State.models)} state models.")


# -------- schemas --------
class ForecastRequest(BaseModel):
    state: str = Field(..., examples=["California"])
    horizon: int = Field(8, ge=1, le=52, examples=[8])


class ForecastPoint(BaseModel):
    step: int
    forecast: float


class ForecastResponse(BaseModel):
    state: str
    model: str
    horizon: int
    last_observed_date: str
    last_observed_value: float
    validation_mape: float
    forecast: List[ForecastPoint]


# -------- endpoints --------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "states_loaded": len(_State.models),
        "registry_loaded": REGISTRY_PATH.exists(),
    }


@app.get("/states")
def list_available_states():
    """List all states with their selected best model."""
    return [
        {
            "state": s,
            "best_model": info["best_model"],
            "validation_mape": round(info["best_metrics"]["mape"], 3),
            "last_date": info["last_date"],
            "n_obs": info["n_obs"],
        }
        for s, info in sorted(_State.registry.items())
    ]


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    if req.state not in _State.models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown state '{req.state}'. See GET /states for valid options.",
        )
    model = _State.models[req.state]
    info = _State.registry[req.state]
    try:
        preds = model.predict(req.horizon)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
    preds = np.clip(np.asarray(preds, dtype=float), 0.0, None)

    last_obs_value = 0.0
    if _State.raw_df is not None:
        sd = get_state_series(_State.raw_df, req.state)
        if len(sd):
            last_obs_value = float(sd["Total"].iloc[-1])

    return ForecastResponse(
        state=req.state,
        model=info["best_model"],
        horizon=req.horizon,
        last_observed_date=info["last_date"],
        last_observed_value=last_obs_value,
        validation_mape=round(info["best_metrics"]["mape"], 3),
        forecast=[ForecastPoint(step=i + 1, forecast=float(v)) for i, v in enumerate(preds)],
    )


@app.get("/metrics/{state}")
def metrics_for_state(state: str):
    if state not in _State.registry:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
    info = _State.registry[state]
    return {
        "state": state,
        "best_model": info["best_model"],
        "all_models": info["all_metrics"],
        "n_obs": info["n_obs"],
        "last_date": info["last_date"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
