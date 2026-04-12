"""
Sprint 11 Tests — Real Data Client + Real Features
=====================================================
All tests use MOCK data — no network calls needed.
Run: python -m pytest tests/models/test_sprint11.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.models.real_features import (
    compute_real_features,
    get_feature_names,
    _compute_funding_features,
    _compute_oi_features,
    _compute_sentiment_features,
    _compute_market_structure_features,
    _compute_onchain_features,
)


# ============================================================
# Fixtures — Mock data matching real API responses
# ============================================================

@pytest.fixture
def mock_ohlcv():
    """500 rows of 1h OHLCV data."""
    np.random.seed(42)
    n = 500
    close = 66000 * np.cumprod(1 + np.random.normal(0, 0.002, n))
    return pd.DataFrame({
        'open': close * (1 + np.random.normal(0, 0.001, n)),
        'high': close * (1 + np.abs(np.random.normal(0, 0.003, n))),
        'low': close * (1 - np.abs(np.random.normal(0, 0.003, n))),
        'close': close,
        'volume': np.random.uniform(100, 1000, n),
    })


@pytest.fixture
def mock_funding_rates():
    """Mock HTX funding rate history (50 records, 8h intervals)."""
    return [
        {"funding_rate": "0.000015862006255903", "funding_time": "1711929600000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0001"},
        {"funding_rate": "-0.000023456", "funding_time": "1711900800000",
         "contract_code": "BTC-USDT", "avg_premium_index": "-0.0002"},
        {"funding_rate": "0.000045678", "funding_time": "1711872000000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0003"},
        {"funding_rate": "0.000012345", "funding_time": "1711843200000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0001"},
        {"funding_rate": "0.000067890", "funding_time": "1711814400000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0005"},
        {"funding_rate": "-0.000034567", "funding_time": "1711785600000",
         "contract_code": "BTC-USDT", "avg_premium_index": "-0.0003"},
        {"funding_rate": "0.000023456", "funding_time": "1711756800000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0002"},
        {"funding_rate": "0.000056789", "funding_time": "1711728000000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0004"},
        {"funding_rate": "-0.000012345", "funding_time": "1711699200000",
         "contract_code": "BTC-USDT", "avg_premium_index": "-0.0001"},
        {"funding_rate": "0.000089012", "funding_time": "1711670400000",
         "contract_code": "BTC-USDT", "avg_premium_index": "0.0006"},
    ]


@pytest.fixture
def mock_open_interest():
    """Mock HTX open interest response."""
    return {
        "symbol": "BTC",
        "contract_code": "BTC-USDT",
        "volume": 32950221.0,
        "amount": 329.502,
        "trade_amount": 21985680.5,
        "trade_turnover": 1465600000.0,
        "trade_volume": 14656000.0,
    }


@pytest.fixture
def mock_fear_greed():
    """Mock Fear & Greed Index data (30 days)."""
    values = [12, 15, 18, 22, 25, 28, 30, 32, 35, 38,
              40, 42, 45, 48, 50, 52, 55, 58, 60, 62,
              55, 50, 45, 40, 35, 30, 25, 20, 15, 10]
    return [
        {"value": str(v), "value_classification":
            "Extreme Fear" if v <= 25 else "Fear" if v <= 40 else
            "Neutral" if v <= 60 else "Greed",
         "timestamp": str(1712000000 - i * 86400)}
        for i, v in enumerate(values)
    ]


@pytest.fixture
def mock_global_market():
    """Mock CoinGecko global market data."""
    return {
        "active_cryptocurrencies": 14532,
        "markets": 1102,
        "total_market_cap": {"usd": 2150000000000},
        "total_volume": {"usd": 85000000000},
        "market_cap_percentage": {
            "btc": 56.19,
            "eth": 13.45,
            "usdt": 4.87,
        },
        "market_cap_change_percentage_24h_usd": -2.35,
    }


@pytest.fixture
def mock_real_data(mock_funding_rates, mock_open_interest,
                   mock_fear_greed, mock_global_market):
    """Complete mock real data matching async_fetch_all_real_data() output."""
    return {
        "funding_rates": mock_funding_rates,
        "open_interest": mock_open_interest,
        "fear_greed": mock_fear_greed,
        "global_market": mock_global_market,
        "hashrate": 870418165711.0,
    }


# ============================================================
# PART 1: Feature Computation Tests
# ============================================================

class TestRealFeatures:
    """Test compute_real_features() with full mock data."""

    def test_returns_dataframe(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        assert isinstance(result, pd.DataFrame)

    def test_correct_row_count(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        assert len(result) == len(mock_ohlcv)

    def test_all_columns_prefixed_real(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        for col in result.columns:
            assert col.startswith("real_"), f"Column {col} missing real_ prefix"

    def test_no_nan_values(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        assert not result.isna().any().any()

    def test_feature_count_28(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        assert len(result.columns) == 28, f"Expected 28, got {len(result.columns)}"

    def test_feature_names_match(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        expected = set(get_feature_names())
        actual = set(result.columns)
        assert expected == actual, f"Missing: {expected - actual}, Extra: {actual - expected}"

    def test_no_infinite_values(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        assert not np.isinf(result.values).any()

    def test_all_numeric(self, mock_real_data, mock_ohlcv):
        result = compute_real_features(mock_real_data, mock_ohlcv)
        for col in result.columns:
            assert pd.api.types.is_numeric_dtype(result[col]), f"{col} not numeric"


class TestFundingFeatures:
    """Test funding rate feature computation."""

    def test_funding_rate_extracted(self, mock_funding_rates, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, mock_funding_rates, len(mock_ohlcv))
        assert "real_funding_rate" in result.columns
        assert result["real_funding_rate"].iloc[0] == pytest.approx(0.000015862006255903, rel=1e-6)

    def test_funding_direction(self, mock_funding_rates, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, mock_funding_rates, len(mock_ohlcv))
        assert result["real_funding_direction"].iloc[0] == 1.0  # Positive rate

    def test_extreme_funding_false_for_normal(self, mock_funding_rates, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, mock_funding_rates, len(mock_ohlcv))
        assert result["real_funding_extreme"].iloc[0] == 0.0  # 0.0000158 < 0.0005

    def test_extreme_funding_true_for_high(self, mock_ohlcv):
        extreme_rates = [{"funding_rate": "0.001", "funding_time": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, extreme_rates, len(mock_ohlcv))
        assert result["real_funding_extreme"].iloc[0] == 1.0

    def test_empty_funding_returns_zeros(self, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, None, len(mock_ohlcv))
        assert all(result[col].iloc[0] == 0.0 for col in result.columns if col.startswith("real_funding"))


class TestSentimentFeatures:
    """Test Fear & Greed feature computation."""

    def test_fear_greed_normalized(self, mock_fear_greed, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, mock_fear_greed, len(mock_ohlcv))
        assert 0 <= result["real_fear_greed"].iloc[0] <= 1.0

    def test_extreme_fear_detected(self, mock_fear_greed, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, mock_fear_greed, len(mock_ohlcv))
        # Value is 12, which is <= 20 → extreme
        assert result["real_sentiment_extreme"].iloc[0] == 1.0

    def test_regime_classification(self, mock_fear_greed, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, mock_fear_greed, len(mock_ohlcv))
        # Value 12 → extreme fear → regime -1.0
        assert result["real_sentiment_regime"].iloc[0] == -1.0

    def test_greed_regime(self, mock_ohlcv):
        greed_data = [{"value": "85", "value_classification": "Extreme Greed", "timestamp": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, greed_data, len(mock_ohlcv))
        assert result["real_sentiment_regime"].iloc[0] == 1.0


class TestOIFeatures:
    """Test open interest feature computation."""

    def test_oi_log_positive(self, mock_open_interest, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_oi_features(features, mock_open_interest, len(mock_ohlcv))
        assert result["real_oi_log"].iloc[0] > 0

    def test_oi_value_positive(self, mock_open_interest, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_oi_features(features, mock_open_interest, len(mock_ohlcv))
        assert result["real_oi_value_log"].iloc[0] > 0


class TestMarketStructure:
    """Test CoinGecko global features."""

    def test_btc_dominance(self, mock_global_market, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_market_structure_features(features, mock_global_market, len(mock_ohlcv))
        assert 0 < result["real_btc_dominance"].iloc[0] < 1.0
        assert result["real_btc_dominance"].iloc[0] == pytest.approx(0.5619, rel=1e-2)

    def test_market_cap_change_negative(self, mock_global_market, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_market_structure_features(features, mock_global_market, len(mock_ohlcv))
        assert result["real_market_cap_change_24h"].iloc[0] < 0  # -2.35%


class TestOnChainFeatures:
    """Test blockchain.info features."""

    def test_hashrate_log(self, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_onchain_features(features, 870418165711.0, len(mock_ohlcv))
        assert result["real_hashrate_log"].iloc[0] > 0

    def test_hashrate_tier_mature(self, mock_ohlcv):
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_onchain_features(features, 870418165711.0, len(mock_ohlcv))
        assert result["real_hashrate_tier"].iloc[0] == 1.0  # > 500B


# ============================================================
# PART 2: Edge Cases
# ============================================================

class TestEdgeCases:
    """Test with missing/partial data."""

    def test_all_none_data(self, mock_ohlcv):
        empty_data = {k: None for k in ["funding_rates", "open_interest",
                                         "fear_greed", "global_market", "hashrate"]}
        result = compute_real_features(empty_data, mock_ohlcv)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(mock_ohlcv)
        assert len(result.columns) == 28

    def test_partial_data(self, mock_funding_rates, mock_ohlcv):
        partial_data = {
            "funding_rates": mock_funding_rates,
            "open_interest": None,
            "fear_greed": None,
            "global_market": None,
            "hashrate": None,
        }
        result = compute_real_features(partial_data, mock_ohlcv)
        assert len(result.columns) == 28
        assert result["real_funding_rate"].iloc[0] != 0.0  # Has funding data
        assert result["real_fear_greed"].iloc[0] == 0.0     # No fear/greed

    def test_empty_ohlcv(self, mock_real_data):
        empty_df = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        result = compute_real_features(mock_real_data, empty_df)
        assert isinstance(result, pd.DataFrame)

    def test_features_concat_with_specialist(self, mock_real_data, mock_ohlcv):
        """Real features should concat cleanly with specialist features."""
        real = compute_real_features(mock_real_data, mock_ohlcv)

        specialist = pd.DataFrame({
            'ema_20': np.random.randn(len(mock_ohlcv)),
            'rsi_14': np.random.uniform(30, 70, len(mock_ohlcv)),
        }, index=mock_ohlcv.index)

        combined = pd.concat([specialist, real], axis=1)
        assert len(combined.columns) == 2 + 28
        assert not combined.isna().any().any()


# ============================================================
# PART 3: Real Data Client Tests (mock network)
# ============================================================

class TestDataClientParsing:
    """Test that feature computation handles various API response formats."""

    def test_funding_rate_string_vs_float(self, mock_ohlcv):
        """API returns funding_rate as string, verify parsing."""
        rates = [{"funding_rate": "0.000123", "funding_time": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, rates, len(mock_ohlcv))
        assert result["real_funding_rate"].iloc[0] == pytest.approx(0.000123, rel=1e-6)

    def test_negative_funding_rate(self, mock_ohlcv):
        rates = [{"funding_rate": "-0.000567", "funding_time": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_funding_features(features, rates, len(mock_ohlcv))
        assert result["real_funding_direction"].iloc[0] == -1.0

    def test_fear_greed_string_value(self, mock_ohlcv):
        """API returns value as string."""
        fg = [{"value": "42", "value_classification": "Fear", "timestamp": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, fg, len(mock_ohlcv))
        assert result["real_fear_greed"].iloc[0] == pytest.approx(0.42, rel=1e-2)

    @pytest.mark.parametrize("value,expected_regime", [
        (10, -1.0), (30, -0.5), (50, 0.0), (70, 0.5), (90, 1.0)
    ])
    def test_sentiment_regime_thresholds(self, mock_ohlcv, value, expected_regime):
        fg = [{"value": str(value), "value_classification": "Test", "timestamp": "123"}]
        features = pd.DataFrame(index=mock_ohlcv.index)
        result = _compute_sentiment_features(features, fg, len(mock_ohlcv))
        assert result["real_sentiment_regime"].iloc[0] == expected_regime
