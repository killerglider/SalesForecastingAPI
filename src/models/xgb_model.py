"""XGBoost forecaster with lag and calendar features. Recursive multi-step prediction."""
import numpy as np
import pandas as pd
import xgboost as xgb
from .base import BaseForecaster
from features import build_feature_frame, FEATURE_COLS, US_HOLIDAYS


class XGBForecaster(BaseForecaster):
    name = "xgboost"

    def __init__(self):
        self.model = None
        self.history = None
        self.median_gap_days = 7

    def fit(self, train_df):
        feats = build_feature_frame(train_df)
        feats = feats.dropna(subset=FEATURE_COLS + ["Total"])
        X = feats[FEATURE_COLS].values
        y = feats["Total"].values
        self.model = xgb.XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            objective="reg:squarederror", n_jobs=1, verbosity=0,
        )
        self.model.fit(X, y)
        self.history = train_df[["Date", "Total"]].copy().reset_index(drop=True)
        diffs = self.history["Date"].diff().dt.days.dropna()
        if len(diffs) > 0:
            self.median_gap_days = max(int(diffs.median()), 1)

    def _make_feature_row(self, hist: pd.DataFrame, next_date: pd.Timestamp) -> np.ndarray:
        d = next_date
        dow = d.dayofweek
        month = d.month
        quarter = d.quarter
        year = d.year
        weekofyear = int(d.isocalendar().week)
        holiday_flag = 0
        for offset in range(7):
            if (d - pd.Timedelta(days=offset)).date() in US_HOLIDAYS:
                holiday_flag = 1
                break
        totals = hist["Total"].values
        n = len(totals)
        lag_1 = totals[-1] if n >= 1 else 0.0
        lag_7 = totals[-7] if n >= 7 else totals[0]
        lag_30 = totals[-30] if n >= 30 else totals[0]
        roll_mean_4 = float(pd.Series(totals).tail(4).mean()) if n >= 1 else 0.0
        roll_std_4 = float(pd.Series(totals).tail(4).std()) if n >= 2 else 0.0
        roll_mean_12 = float(pd.Series(totals).tail(12).mean()) if n >= 1 else 0.0
        roll_std_12 = float(pd.Series(totals).tail(12).std()) if n >= 2 else 0.0
        return np.array([dow, month, quarter, year, weekofyear, holiday_flag,
                         lag_1, lag_7, lag_30,
                         roll_mean_4, roll_std_4, roll_mean_12, roll_std_12], dtype=float)

    def predict(self, horizon: int) -> np.ndarray:
        hist = self.history.copy()
        last_date = hist["Date"].iloc[-1]
        preds = []
        for i in range(horizon):
            next_date = last_date + pd.Timedelta(days=self.median_gap_days * (i + 1))
            x = self._make_feature_row(hist, next_date).reshape(1, -1)
            yhat = float(self.model.predict(x)[0])
            preds.append(yhat)
            hist = pd.concat(
                [hist, pd.DataFrame({"Date": [next_date], "Total": [yhat]})],
                ignore_index=True,
            )
        return np.array(preds, dtype=float)
