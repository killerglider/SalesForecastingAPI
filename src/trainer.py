"""
Train all models for every state, evaluate on a holdout, and pick the best per state.

Outputs:
- artifacts/<state>__<model>.pkl  : best model artifact for each state
- artifacts/registry.json         : { state: { best_model, metrics: {...}, all_metrics: {...} } }
- artifacts/leaderboard.csv       : per (state, model) MAPE/RMSE/MAE for transparency
"""
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# allow running as `python trainer.py` from src/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import load_raw, get_state_series, list_states
from features import time_series_split
from models import ALL_MODELS

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("trainer")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    eps = 1e-9
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {"mape": mape, "rmse": rmse, "mae": mae}


def train_state(state: str, state_df: pd.DataFrame, test_size: int = 8) -> dict:
    train, test = time_series_split(state_df, test_size=test_size)
    y_test = test["Total"].values
    results = {}
    fitted_models = {}
    for name, cls in ALL_MODELS.items():
        t0 = time.time()
        try:
            m = cls()
            m.fit(train)
            pred = m.predict(test_size)
            mt = metrics(y_test, pred)
            mt["seconds"] = round(time.time() - t0, 2)
            results[name] = mt
            fitted_models[name] = m
        except Exception as e:
            log.warning(f"  [{state}] {name} failed: {type(e).__name__}: {e}")
            results[name] = {"mape": float("inf"), "rmse": float("inf"),
                             "mae": float("inf"), "seconds": round(time.time() - t0, 2),
                             "error": f"{type(e).__name__}: {e}"}
    # pick winner by MAPE (most interpretable for sales)
    best_name = min(results, key=lambda n: results[n]["mape"])
    best_model = fitted_models.get(best_name)
    if best_model is None:
        # nothing trained successfully - shouldn't happen but fail safe
        raise RuntimeError(f"All models failed for {state}")

    # refit best model on FULL series for production use (so predictions extend from
    # the true last observation, not from the holdout boundary)
    final = ALL_MODELS[best_name]()
    final.fit(state_df)

    artifact_path = ARTIFACTS / f"{state.replace(' ', '_')}__{best_name}.pkl"
    joblib.dump(final, artifact_path)

    return {
        "state": state,
        "best_model": best_name,
        "best_metrics": results[best_name],
        "all_metrics": results,
        "artifact_path": str(artifact_path),
        "n_obs": int(len(state_df)),
        "last_date": str(state_df["Date"].iloc[-1].date()),
    }


def main(test_size: int = 8):
    df = load_raw()
    states = list_states(df)
    log.info(f"Training on {len(states)} states, test_size={test_size}")
    registry = {}
    leaderboard_rows = []
    for i, state in enumerate(states, 1):
        sd = get_state_series(df, state)
        if len(sd) <= test_size + 30:  # need at least 30 for lag_30
            log.warning(f"[{i}/{len(states)}] {state}: too short ({len(sd)} obs), skipping")
            continue
        log.info(f"[{i}/{len(states)}] {state}  ({len(sd)} obs)")
        try:
            res = train_state(state, sd, test_size=test_size)
            registry[state] = res
            for model_name, m in res["all_metrics"].items():
                leaderboard_rows.append({
                    "state": state, "model": model_name,
                    "mape": m["mape"], "rmse": m["rmse"], "mae": m["mae"],
                    "seconds": m.get("seconds"),
                    "best": (model_name == res["best_model"]),
                })
            log.info(f"   -> winner: {res['best_model']} (MAPE={res['best_metrics']['mape']:.2f}%)")
        except Exception:
            log.error(f"   -> failed for {state}\n{traceback.format_exc()}")

    with open(ARTIFACTS / "registry.json", "w") as f:
        json.dump(registry, f, indent=2, default=str)
    pd.DataFrame(leaderboard_rows).to_csv(ARTIFACTS / "leaderboard.csv", index=False)

    # quick summary
    if registry:
        winners = pd.Series([r["best_model"] for r in registry.values()])
        log.info("=" * 50)
        log.info(f"Trained {len(registry)} states. Winning model counts:")
        for name, count in winners.value_counts().items():
            log.info(f"  {name:10s} {count}")
        avg_mape = np.mean([r["best_metrics"]["mape"] for r in registry.values()])
        log.info(f"Mean best-model MAPE across states: {avg_mape:.2f}%")


if __name__ == "__main__":
    main()
