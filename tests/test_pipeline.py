"""Minimal smoke test — run with `python -m pytest tests/` or `python tests/test_pipeline.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import load_raw, get_state_series, list_states
from features import build_feature_frame, time_series_split, FEATURE_COLS


def test_data_loads():
    df = load_raw()
    assert len(df) > 0
    assert df["State"].nunique() >= 40
    assert "Date" in df.columns and "Total" in df.columns


def test_features_have_required_columns():
    df = load_raw()
    sd = get_state_series(df, "California")
    feats = build_feature_frame(sd)
    for col in ["lag_1", "lag_7", "lag_30", "roll_mean_4", "roll_std_4",
                "dow", "month", "holiday_flag"]:
        assert col in feats.columns, f"missing {col}"


def test_split_no_leakage():
    df = load_raw()
    sd = get_state_series(df, "California")
    feats = build_feature_frame(sd)
    train, test = time_series_split(feats, test_size=8)
    assert len(test) == 8
    # train must precede test in time
    assert train["Date"].max() < test["Date"].min()


if __name__ == "__main__":
    test_data_loads()
    test_features_have_required_columns()
    test_split_no_leakage()
    print("All smoke tests passed.")
