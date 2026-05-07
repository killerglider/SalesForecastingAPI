"""Base interface every forecasting model implements."""
from abc import ABC, abstractmethod
import numpy as np


class BaseForecaster(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train_df) -> None:
        """Fit on a per-state dataframe with at least Date and Total columns."""
        ...

    @abstractmethod
    def predict(self, horizon: int) -> np.ndarray:
        """Return an array of length `horizon` with point forecasts."""
        ...
