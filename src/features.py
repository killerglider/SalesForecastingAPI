"""
Feature engineering for time series forecasting.

Required features per the brief:
- Lag features (t-1, t-7, t-30) — interpreted as observation lags (weeks)
- Rolling mean / std
- Day of week, month, holiday flag
- Time-series-aware train/validation split (no leakage)
"""
import pandas as pd
import numpy as np
import holidays


US_HOLIDAYS = holidays.US()


def add_calendar_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out[date_col])
    out["dow"] = d.dt.dayofweek
    out["month"] = d.dt.month
    out["quarter"] = d.dt.quarter
    out["year"] = d.dt.year
    out["weekofyear"] = d.dt.isocalendar().week.astype(int)
    def is_holiday_window(d_):
        for offset in range(7):
            if (d_ - pd.Timedelta(days=offset)).date() in US_HOLIDAYS:
                return 1
        return 0
    out["holiday_flag"] = d.apply(is_holiday_window).astype(int)
    return out


def add_lag_features(df: pd.DataFrame, target: str = "Total",
                     lags=(1, 7, 30)) -> pd.DataFrame:
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, target: str = "Total",
                         windows=(4, 12)) -> pd.DataFrame:
    out = df.copy()
    for w in windows:
        out[f"roll_mean_{w}"] = out[target].shift(1).rolling(w).mean()
        out[f"roll_std_{w}"] = out[target].shift(1).rolling(w).std()
    return out


def build_feature_frame(state_df: pd.DataFrame, target: str = "Total") -> pd.DataFrame:
    out = add_calendar_features(state_df)
    out = add_lag_features(out, target=target)
    out = add_rolling_features(out, target=target)
    return out


def time_series_split(df: pd.DataFrame, test_size: int = 8) -> tuple:
    if len(df) <= test_size:
        raise ValueError(f"Series length {len(df)} too short for test_size={test_size}")
    train = df.iloc[:-test_size].copy()
    test = df.iloc[-test_size:].copy()
    return train, test


FEATURE_COLS = [
    "dow", "month", "quarter", "year", "weekofyear", "holiday_flag",
    "lag_1", "lag_7", "lag_30",
    "roll_mean_4", "roll_std_4", "roll_mean_12", "roll_std_12",
]


if __name__ == "__main__":
    from data_loader import load_raw, get_state_series
    df = load_raw()
    state_df = get_state_series(df, "California")
    feats = build_feature_frame(state_df)
    print(feats.tail(5))
    print("Columns:", feats.columns.tolist())
    train, test = time_series_split(feats, test_size=8)
    print(f"Train: {len(train)}, Test: {len(test)}")
