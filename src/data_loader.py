"""
Data loading and cleaning for the forecasting system.

Decisions documented:
- Source data has irregular weekly spacing (mostly 7 days, but with gaps of 3, 5, 8, 9, 12 days).
- Per assignment scope, we keep the ORIGINAL dates and treat each row as one weekly observation
  (i.e., we model the sequence indexed by observation order, with date as metadata).
- For lag features that need a regular grid, we use the per-state row ordering by date.
"""
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sales_data.xlsx"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Total"]).copy()
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
    df = df.dropna(subset=["Total"])
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    return df


def get_state_series(df: pd.DataFrame, state: str) -> pd.DataFrame:
    sub = df[df["State"] == state][["Date", "Total"]].copy()
    sub = sub.sort_values("Date").reset_index(drop=True)
    sub = sub.drop_duplicates(subset=["Date"], keep="first").reset_index(drop=True)
    return sub


def list_states(df: pd.DataFrame) -> list:
    return sorted(df["State"].unique().tolist())


if __name__ == "__main__":
    df = load_raw()
    print(f"Loaded {len(df)} rows, {df['State'].nunique()} states")
    print(f"Date range: {df['Date'].min()} -> {df['Date'].max()}")
    print(f"Sample state (California): {len(get_state_series(df, 'California'))} obs")
