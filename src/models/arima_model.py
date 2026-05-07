"""ARIMA / SARIMA forecaster. Uses a fixed-but-reasonable spec for speed."""
import warnings
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from .base import BaseForecaster

warnings.filterwarnings("ignore")


class ARIMAForecaster(BaseForecaster):
    name = "arima"

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 0, 1, 52)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.fitted = None

    def fit(self, train_df):
        y = train_df["Total"].astype(float).values
        self._y = y
        # Try a sequence of specs from most-expressive to safest. Sanity-check the
        # forecast against the data range; fall back on numerical blow-ups.
        specs = [
            ((1, 1, 1), self.seasonal_order),
            ((1, 1, 1), (0, 0, 0, 0)),
            ((0, 1, 1), (0, 0, 0, 0)),
        ]
        y_max = max(abs(y.min()), abs(y.max()))
        for order, seasonal in specs:
            try:
                model = SARIMAX(
                    y, order=order, seasonal_order=seasonal,
                    enforce_stationarity=False, enforce_invertibility=False,
                )
                fitted = model.fit(disp=False, maxiter=50)
                fc_check = np.asarray(fitted.forecast(steps=horizon if False else 8), dtype=float)
                # Sales must be non-negative and within ~10x of historical scale
                if (np.all(np.isfinite(fc_check))
                        and np.all(fc_check >= 0)
                        and np.all(fc_check < 10 * y_max)):
                    self.fitted = fitted
                    return
            except Exception:
                continue
        self.fitted = None

    def predict(self, horizon: int) -> np.ndarray:
        if self.fitted is None:
            y = self._y
            if len(y) >= horizon:
                return y[-horizon:].astype(float)
            return np.full(horizon, float(y[-1]))
        fc = np.asarray(self.fitted.forecast(steps=horizon), dtype=float)
        # Clip to non-negative — sales can't be negative
        return np.clip(fc, 0.0, None)
