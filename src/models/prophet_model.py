"""Facebook Prophet forecaster."""
import logging
import numpy as np
import pandas as pd
from .base import BaseForecaster

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


class ProphetForecaster(BaseForecaster):
    name = "prophet"

    def __init__(self):
        self.model = None
        self.last_date = None
        self.median_gap_days = 7

    def fit(self, train_df):
        from prophet import Prophet
        d = train_df[["Date", "Total"]].rename(columns={"Date": "ds", "Total": "y"})
        d = d.sort_values("ds")
        diffs = d["ds"].diff().dt.days.dropna()
        if len(diffs) > 0:
            self.median_gap_days = max(int(diffs.median()), 1)
        self.last_date = d["ds"].iloc[-1]
        self.model = Prophet(
            yearly_seasonality=True, weekly_seasonality=False,
            daily_seasonality=False, interval_width=0.8,
        )
        self.model.fit(d)

    def predict(self, horizon: int) -> np.ndarray:
        future_dates = [
            self.last_date + pd.Timedelta(days=self.median_gap_days * (i + 1))
            for i in range(horizon)
        ]
        future = pd.DataFrame({"ds": future_dates})
        fc = self.model.predict(future)
        return fc["yhat"].values.astype(float)
