"""Tiny LSTM forecaster — kept small for fast training across 43 states."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from .base import BaseForecaster

torch.set_num_threads(1)


class _LSTMNet(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMForecaster(BaseForecaster):
    name = "lstm"

    def __init__(self, lookback: int = 12, hidden: int = 32, epochs: int = 30, lr: float = 1e-2):
        self.lookback = lookback
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self.mean = 0.0
        self.std = 1.0
        self.history_scaled = None
        self.median_gap_days = 7
        self.last_date = None

    def _scale(self, y):
        return (y - self.mean) / (self.std + 1e-8)

    def _unscale(self, y):
        return y * (self.std + 1e-8) + self.mean

    def fit(self, train_df):
        y = train_df["Total"].astype(float).values
        self.mean = y.mean()
        self.std = y.std()
        ys = self._scale(y)
        if len(ys) <= self.lookback + 1:
            self.lookback = max(2, len(ys) - 2)
        X, Y = [], []
        for i in range(len(ys) - self.lookback):
            X.append(ys[i:i + self.lookback])
            Y.append(ys[i + self.lookback])
        X = np.array(X, dtype=np.float32).reshape(-1, self.lookback, 1)
        Y = np.array(Y, dtype=np.float32).reshape(-1, 1)
        Xt = torch.from_numpy(X)
        Yt = torch.from_numpy(Y)

        self.model = _LSTMNet(hidden=self.hidden)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self.model(Xt)
            loss = loss_fn(pred, Yt)
            loss.backward()
            opt.step()

        self.history_scaled = ys.tolist()
        diffs = pd.Series(train_df["Date"].values).diff().dt.days.dropna()
        if len(diffs) > 0:
            self.median_gap_days = max(int(diffs.median()), 1)
        self.last_date = pd.Timestamp(train_df["Date"].iloc[-1])

    def predict(self, horizon: int) -> np.ndarray:
        self.model.eval()
        hist = list(self.history_scaled)
        preds = []
        with torch.no_grad():
            for _ in range(horizon):
                window = np.array(hist[-self.lookback:], dtype=np.float32).reshape(1, self.lookback, 1)
                yhat_s = float(self.model(torch.from_numpy(window)).item())
                preds.append(yhat_s)
                hist.append(yhat_s)
        return self._unscale(np.array(preds, dtype=float))
