"""
test_sprint11.py — Sprint 11 Tests
Multi-Timeframe Features + Confidence Fix

Run: python -m pytest tests/models/test_sprint11.py -v
Location: tests/models/test_sprint11.py
"""

import numpy as np
import pandas as pd
import pytest

from src.models.multi_timeframe_features import (
    compute_multi_timeframe_features,
    get_feature_names,
    _upsample,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int, price: float = 66000.0, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    ts = pd.date_range("2026-01-01", periods=n, freq="1h")
    ret = np.random.normal(0, 0.002, n)
    close = price * np.cumprod(1 + ret)
    high   = close * (1 + np.abs(np.random.normal(0, 0.003, n)))
    low    = close * (1 - np.abs(np.random.normal(0, 0.003, n)))
    open_  = close * (1 + np.random.normal(0, 0.001, n))
    vol    = np.random.uniform(100, 1000, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=ts
    )


def _resample(df_1h: pd.DataFrame, freq: str) -> pd.DataFrame:
    return df_1h.resample(freq).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()


@pytest.fixture
def data():
    df_1h = _make_ohlcv(500)
    df_4h = _resample(df_1h, "4h")
    df_1d = _resample(df_1h, "1D")
    return df_1h, df_4h, df_1d


@pytest.fixture
def data_no_1d():
    df_1h = _make_ohlcv(500)
    df_4h = _resample(df_1h, "4h")
    return df_1h, df_4h


# ─── Feature Computation Tests ───────────────────────────────────────────────

class TestMTFFeatures:

    def test_returns_dataframe(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert isinstance(result, pd.DataFrame)

    def test_correct_row_count(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert len(result) == len(df_1h)

    def test_all_columns_have_mtf_prefix(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        for col in result.columns:
            assert col.startswith("mtf_"), f"Column {col} missing mtf_ prefix"

    def test_no_nan_values(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert not result.isna().any().any()

    def test_no_infinite_values(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert not np.isinf(result.values).any()

    def test_expected_columns_present(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        expected = set(get_feature_names())
        actual = set(result.columns)
        assert expected == actual, f"Missing: {expected - actual}, Extra: {actual - expected}"

    def test_trend_alignment_range(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        # With 1d: -3 to +3; without: -2 to +2
        assert result["mtf_trend_alignment"].between(-3, 3).all()

    def test_all_aligned_binary(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert set(result["mtf_all_aligned"].unique()).issubset({0.0, 1.0})

    def test_vol_expanding_binary(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert set(result["mtf_vol_expanding"].unique()).issubset({0.0, 1.0})

    def test_breakout_score_bounded(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert result["mtf_breakout_score"].between(0.0, 1.0).all()

    def test_all_numeric(self, data):
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        for col in result.columns:
            assert pd.api.types.is_numeric_dtype(result[col])

    def test_values_clipped(self, data):
        """No value should exceed the -10 to +10 clip range."""
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert result.values.min() >= -10.0
        assert result.values.max() <= 10.0


class TestMTFWithout1D:
    """MTF features should work gracefully without 1d data."""

    def test_works_without_1d(self, data_no_1d):
        df_1h, df_4h = data_no_1d
        result = compute_multi_timeframe_features(df_1h, df_4h)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df_1h)

    def test_no_nan_without_1d(self, data_no_1d):
        df_1h, df_4h = data_no_1d
        result = compute_multi_timeframe_features(df_1h, df_4h)
        assert not result.isna().any().any()

    def test_1d_ema_column_zeros_without_1d(self, data_no_1d):
        """mtf_price_vs_1d_ema should be 0 when no 1d data."""
        df_1h, df_4h = data_no_1d
        result = compute_multi_timeframe_features(df_1h, df_4h)
        assert (result["mtf_price_vs_1d_ema"] == 0.0).all()

    def test_empty_4h_returns_empty(self):
        df_1h = _make_ohlcv(300)
        df_4h_empty = pd.DataFrame(columns=["open","high","low","close","volume"])
        result = compute_multi_timeframe_features(df_1h, df_4h_empty)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 0  # empty — graceful


class TestMTFMultiplePairs:

    @pytest.mark.parametrize("price,seed", [
        (66000, 1), (2000, 2), (80, 3), (600, 4)
    ])
    def test_all_four_pairs(self, price, seed):
        df_1h = _make_ohlcv(300, price, seed)
        df_4h = _resample(df_1h, "4h")
        df_1d = _resample(df_1h, "1D")
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert len(result) == len(df_1h)
        assert not result.isna().any().any()
        assert not np.isinf(result.values).any()


class TestUpsample:

    def test_output_length_matches_target(self):
        src_idx = pd.date_range("2026-01-01", periods=5,  freq="4h")
        tgt_idx = pd.date_range("2026-01-01", periods=20, freq="1h")
        src = pd.DataFrame({"close": range(5)}, index=src_idx)
        tgt = pd.DataFrame({"close": range(20)}, index=tgt_idx)
        s   = pd.Series([10, 20, 30, 40, 50], index=src_idx)
        result = _upsample(s, src, tgt)
        assert len(result) == 20

    def test_forward_fill_works(self):
        src_idx = pd.date_range("2026-01-01", periods=2,  freq="4h")
        tgt_idx = pd.date_range("2026-01-01", periods=8,  freq="1h")
        src = pd.DataFrame({"close": [100, 200]}, index=src_idx)
        tgt = pd.DataFrame({"close": range(8)},  index=tgt_idx)
        s   = pd.Series([100, 200], index=src_idx)
        result = _upsample(s, src, tgt)
        assert result.iloc[0] == 100
        assert result.iloc[-1] == 200


# ─── Confidence Fix Test ──────────────────────────────────────────────────────

class TestConfidenceCap:
    """Verify meta_model confidence never returns 1.0."""

    def test_adaptive_confidence_capped_at_095(self):
        """With 6/6 agreement + max bonus, confidence should be < 1.0."""
        from src.models.meta_model import MetaModel
        mm = MetaModel()

        # All 6 specialists agree with identical signals
        signals = {
            "trend":      {"direction": "sideways", "confidence": 0.90},
            "momentum":   {"direction": "sideways", "confidence": 0.90},
            "volatility": {"direction": "sideways", "confidence": 0.90},
            "volume":     {"direction": "sideways", "confidence": 0.90},
            "sentiment":  {"direction": "sideways", "confidence": 0.90},
            "onchain":    {"direction": "sideways", "confidence": 0.90},
        }
        adjusted = mm._adaptive_confidence(signals, "sideways", 0.90)
        assert adjusted <= 0.95, f"Confidence {adjusted} exceeds 0.95 cap"
        assert adjusted > 0.0


# ─── Integration ─────────────────────────────────────────────────────────────

class TestIntegration:

    def test_mtf_concats_with_specialist_features(self, data):
        """MTF features should concat cleanly with any specialist output."""
        df_1h, df_4h, df_1d = data
        mtf = compute_multi_timeframe_features(df_1h, df_4h, df_1d)

        mock_specialist = pd.DataFrame({
            "ema_20": np.random.randn(len(df_1h)),
            "rsi_14": np.random.uniform(30, 70, len(df_1h)),
        }, index=df_1h.index)

        combined = pd.concat([mock_specialist, mtf], axis=1)
        assert not combined.isna().any().any()
        assert len(combined.columns) == len(mock_specialist.columns) + len(mtf.columns)

    def test_feature_count_is_20(self, data):
        """Sprint 11 adds exactly 20 MTF features."""
        df_1h, df_4h, df_1d = data
        result = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        assert len(result.columns) == 20, (
            f"Expected 20 MTF features, got {len(result.columns)}: {list(result.columns)}"
        )
