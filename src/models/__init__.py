"""Forecasting models with a unified BaseForecaster interface."""
from .base import BaseForecaster
from .arima_model import ARIMAForecaster
from .prophet_model import ProphetForecaster
from .xgb_model import XGBForecaster
from .lstm_model import LSTMForecaster

ALL_MODELS = {
    "arima": ARIMAForecaster,
    "prophet": ProphetForecaster,
    "xgboost": XGBForecaster,
    "lstm": LSTMForecaster,
}
