"""
Real External Features — Sprint 11
=====================================
Computes ML features from REAL external data sources,
replacing the synthetic proxies in sentiment_features.py
and onchain_features.py.

Input: Raw data from real_data_client.py
Output: DataFrame with columns prefixed 'real_' for clarity

Feature groups:
  1. Funding Rate features (8) — from HTX derivatives
  2. Open Interest features (4) — from HTX derivatives
  3. Sentiment features (5) — from Fear & Greed Index
  4. Market Structure features (5) — from CoinGecko global
  5. On-Chain features (4) — from blockchain.info
  6. Cross-Exchange features (2) — price divergence
  = 28 total features from REAL data

Fits into: src/models/ alongside features.py, momentum_features.py, etc.
"""

import logging
import numpy as np
import pandas as pd

from typing import Any, Optional

logger = logging.getLogger(__name__)


def compute_real_features(
    real_data: dict[str, Any],
    df_1h: pd.DataFrame,
    pair: str = "BTC/USDT",
) -> pd.DataFrame:
    """
    Compute features from real external data sources.

    Args:
        real_data: Output from real_data_client.async_fetch_all_real_data()
                   Keys: funding_rates, open_interest, fear_greed,
                         global_market, hashrate
        df_1h: The 1h OHLCV DataFrame (used for length alignment)
        pair: Trading pair name

    Returns:
        DataFrame with real_ prefixed features, same length as df_1h.
    """
    n_rows = len(df_1h)
    features = pd.DataFrame(index=df_1h.index)

    try:
        # --- 1. Funding Rate Features ---
        features = _compute_funding_features(
            features, real_data.get("funding_rates"), n_rows
        )

        # --- 2. Open Interest Features ---
        features = _compute_oi_features(
            features, real_data.get("open_interest"), n_rows
        )

        # --- 3. Sentiment Features (Fear & Greed) ---
        features = _compute_sentiment_features(
            features, real_data.get("fear_greed"), n_rows
        )

        # --- 4. Market Structure Features ---
        features = _compute_market_structure_features(
            features, real_data.get("global_market"), n_rows, pair
        )

        # --- 5. On-Chain Features ---
        features = _compute_onchain_features(
            features, real_data.get("btc_hashrate"), n_rows
        )

        # --- 6. Cross-Exchange Features ---
        features = _compute_cross_exchange_features(
            features, real_data, df_1h, pair
        )

        # Fill NaN with 0 (safe default for features)
        features = features.fillna(0.0)

        logger.info(
            f"Real features computed for {pair}: "
            f"{len(features.columns)} columns, {n_rows} rows"
        )

    except Exception as e:
        logger.error(f"Error computing real features: {e}")
        return pd.DataFrame(index=df_1h.index)

    return features


# ================================================================
# 1. FUNDING RATE FEATURES (8 features)
# ================================================================

def _compute_funding_features(
    features: pd.DataFrame,
    funding_rates: Optional[list[dict]],
    n_rows: int,
) -> pd.DataFrame:
    """
    Features from HTX perpetual swap funding rates.

    Funding rate > 0 means longs pay shorts (bullish crowding).
    Funding rate < 0 means shorts pay longs (bearish crowding).
    """
    if not funding_rates or len(funding_rates) == 0:
        logger.warning("No funding rate data, using zeros")
        for col in _funding_feature_names():
            features[col] = 0.0
        return features

    # Extract funding rates (most recent first)
    rates = [float(r.get("funding_rate", 0)) for r in funding_rates]

    # Current funding rate (most recent)
    current_rate = rates[0] if rates else 0.0
    features["real_funding_rate"] = current_rate

    # Funding rate direction (-1, 0, +1)
    features["real_funding_direction"] = float(np.sign(current_rate))

    # Funding rate magnitude (absolute value, normalized)
    # Typical range: -0.001 to +0.001, extreme: -0.01 to +0.01
    features["real_funding_magnitude"] = min(abs(current_rate) * 1000, 10.0)

    # Funding rate vs average (deviation from recent mean)
    if len(rates) >= 3:
        avg_rate = np.mean(rates[:min(len(rates), 24)])  # ~8 days of 8h funding
        features["real_funding_vs_avg"] = current_rate - avg_rate
    else:
        features["real_funding_vs_avg"] = 0.0

    # Funding trend (are rates increasing or decreasing?)
    if len(rates) >= 6:
        recent_avg = np.mean(rates[:3])
        older_avg = np.mean(rates[3:6])
        features["real_funding_trend"] = float(np.sign(recent_avg - older_avg))
    else:
        features["real_funding_trend"] = 0.0

    # Extreme funding detector (abs rate > 0.0005 is notable)
    features["real_funding_extreme"] = float(abs(current_rate) > 0.0005)

    # Consecutive same-sign funding (persistence)
    consecutive = 0
    if rates:
        sign = np.sign(rates[0])
        for r in rates:
            if np.sign(r) == sign:
                consecutive += 1
            else:
                break
    features["real_funding_persistence"] = min(consecutive / 10.0, 1.0)

    # Funding volatility (std of recent rates)
    if len(rates) >= 5:
        features["real_funding_volatility"] = float(np.std(rates[:10])) * 10000
    else:
        features["real_funding_volatility"] = 0.0

    # Broadcast to all rows (funding updates every 8h, constant between)
    for col in _funding_feature_names():
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


def _funding_feature_names() -> list[str]:
    return [
        "real_funding_rate", "real_funding_direction", "real_funding_magnitude",
        "real_funding_vs_avg", "real_funding_trend", "real_funding_extreme",
        "real_funding_persistence", "real_funding_volatility",
    ]


# ================================================================
# 2. OPEN INTEREST FEATURES (4 features)
# ================================================================

def _compute_oi_features(
    features: pd.DataFrame,
    oi_data: Optional[dict],
    n_rows: int,
) -> pd.DataFrame:
    """
    Features from HTX open interest data.

    High OI = lots of positions open = potential for volatility.
    OI rising with price = genuine trend.
    OI rising against price = tension building.
    """
    if not oi_data:
        logger.warning("No OI data, using zeros")
        for col in _oi_feature_names():
            features[col] = 0.0
        return features

    volume = float(oi_data.get("volume", 0))
    value = float(oi_data.get("trade_amount", 0))  # USDT value
    turnover = float(oi_data.get("trade_turnover", 0))

    # Normalized OI (log scale, contracts)
    features["real_oi_log"] = np.log1p(volume) / 20.0  # Normalize to ~0-1 range

    # OI value in USDT (log scale)
    features["real_oi_value_log"] = np.log1p(value) / 25.0

    # OI concentration (high value = large positions)
    if volume > 0 and value > 0:
        avg_position_size = value / volume
        features["real_oi_avg_position"] = np.log1p(avg_position_size) / 10.0
    else:
        features["real_oi_avg_position"] = 0.0

    # Turnover ratio (trading activity vs outstanding positions)
    if volume > 0:
        features["real_oi_turnover_ratio"] = min(turnover / (value + 1), 5.0) / 5.0
    else:
        features["real_oi_turnover_ratio"] = 0.0

    # Broadcast to all rows
    for col in _oi_feature_names():
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


def _oi_feature_names() -> list[str]:
    return [
        "real_oi_log", "real_oi_value_log",
        "real_oi_avg_position", "real_oi_turnover_ratio",
    ]


# ================================================================
# 3. SENTIMENT FEATURES — Fear & Greed (5 features)
# ================================================================

def _compute_sentiment_features(
    features: pd.DataFrame,
    fear_greed: Optional[list[dict]],
    n_rows: int,
) -> pd.DataFrame:
    """
    Features from the real Crypto Fear & Greed Index.

    Scale: 0 = Extreme Fear, 100 = Extreme Greed.
    """
    if not fear_greed or len(fear_greed) == 0:
        logger.warning("No Fear & Greed data, using zeros")
        for col in _sentiment_feature_names():
            features[col] = 0.0
        return features

    values = [int(d.get("value", 50)) for d in fear_greed]
    current = values[0]

    # Normalized current value (0-1)
    features["real_fear_greed"] = current / 100.0

    # Fear/Greed regime: -1 (extreme fear), 0 (neutral), +1 (extreme greed)
    if current <= 25:
        regime = -1.0
    elif current <= 40:
        regime = -0.5
    elif current <= 60:
        regime = 0.0
    elif current <= 75:
        regime = 0.5
    else:
        regime = 1.0
    features["real_sentiment_regime"] = regime

    # Sentiment change (today vs 7 days ago)
    if len(values) >= 7:
        features["real_sentiment_change_7d"] = (current - values[6]) / 100.0
    else:
        features["real_sentiment_change_7d"] = 0.0

    # Sentiment momentum (3-day avg vs 10-day avg)
    if len(values) >= 10:
        short_avg = np.mean(values[:3])
        long_avg = np.mean(values[:10])
        features["real_sentiment_momentum"] = (short_avg - long_avg) / 100.0
    else:
        features["real_sentiment_momentum"] = 0.0

    # Extreme detector (below 20 or above 80)
    features["real_sentiment_extreme"] = float(current <= 20 or current >= 80)

    # Broadcast
    for col in _sentiment_feature_names():
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


def _sentiment_feature_names() -> list[str]:
    return [
        "real_fear_greed", "real_sentiment_regime",
        "real_sentiment_change_7d", "real_sentiment_momentum",
        "real_sentiment_extreme",
    ]


# ================================================================
# 4. MARKET STRUCTURE FEATURES — CoinGecko (5 features)
# ================================================================

def _compute_market_structure_features(
    features: pd.DataFrame,
    global_data: Optional[dict],
    n_rows: int,
    pair: str = "BTC/USDT",
) -> pd.DataFrame:
    """
    Features from CoinGecko global market metrics.

    BTC dominance rising = risk-off (flight to BTC from alts).
    BTC dominance falling = risk-on (alt season).
    """
    if not global_data:
        logger.warning("No global market data, using zeros")
        for col in _market_structure_feature_names():
            features[col] = 0.0
        return features

    mcp = global_data.get("market_cap_percentage", {})
    btc_dom = mcp.get("btc", 50.0)
    eth_dom = mcp.get("eth", 15.0)

    # BTC dominance (normalized around 50%)
    features["real_btc_dominance"] = btc_dom / 100.0

    # ETH/BTC dominance ratio (alt strength indicator)
    features["real_eth_btc_ratio"] = eth_dom / (btc_dom + 0.01)

    # Market cap change 24h
    mc_change = global_data.get("market_cap_change_percentage_24h_usd", 0)
    features["real_market_cap_change_24h"] = mc_change / 10.0  # Normalize

    # Active cryptocurrencies (market breadth)
    active = global_data.get("active_cryptocurrencies", 10000)
    features["real_market_breadth"] = np.log1p(active) / 12.0

    # Total market cap tier (log scale)
    total_mc = global_data.get("total_market_cap", {}).get("usd", 0)
    features["real_total_market_cap_log"] = np.log1p(total_mc) / 35.0

    # Broadcast
    for col in _market_structure_feature_names():
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


def _market_structure_feature_names() -> list[str]:
    return [
        "real_btc_dominance", "real_eth_btc_ratio",
        "real_market_cap_change_24h", "real_market_breadth",
        "real_total_market_cap_log",
    ]


# ================================================================
# 5. ON-CHAIN FEATURES — blockchain.info (4 features)
# ================================================================

def _compute_onchain_features(
    features: pd.DataFrame,
    hashrate: Optional[float],
    n_rows: int,
) -> pd.DataFrame:
    """
    Features from real Bitcoin on-chain data.

    Hashrate = miner confidence in network value.
    Rising hashrate = bullish long-term signal.
    """
    if hashrate is None:
        logger.warning("No hashrate data, using zeros")
        for col in _onchain_feature_names():
            features[col] = 0.0
        return features

    # Hashrate (log normalized)
    features["real_hashrate_log"] = np.log1p(hashrate) / 30.0

    # Hashrate tier (approximate era detection)
    # <100B = early, 100B-500B = growth, >500B = mature
    if hashrate < 100e9:
        tier = 0.0
    elif hashrate < 500e9:
        tier = 0.5
    else:
        tier = 1.0
    features["real_hashrate_tier"] = tier

    # Hashrate magnitude (raw scale indicator)
    features["real_hashrate_magnitude"] = min(hashrate / 1e12, 2.0)

    # Network security score (higher hashrate = more secure = more valuable)
    features["real_network_security"] = min(np.log10(hashrate + 1) / 12.0, 1.0)

    # Broadcast
    for col in _onchain_feature_names():
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


def _onchain_feature_names() -> list[str]:
    return [
        "real_hashrate_log", "real_hashrate_tier",
        "real_hashrate_magnitude", "real_network_security",
    ]


# ================================================================
# 6. CROSS-EXCHANGE FEATURES (2 features)
# ================================================================

def _compute_cross_exchange_features(
    features: pd.DataFrame,
    real_data: dict[str, Any],
    df_1h: pd.DataFrame,
    pair: str,
) -> pd.DataFrame:
    """
    Price divergence between HTX and external sources.
    Large divergence can signal exchange-specific events.
    """
    # Get HTX price from OHLCV
    htx_price = df_1h["close"].iloc[-1] if len(df_1h) > 0 else 0

    # Get external prices
    global_data = real_data.get("global_market")

    # Basis: perp vs spot price difference (requires perp kline data)
    # For now, use a simple 0 placeholder — we'll compute this in the pipeline
    # when we have both spot and perp prices available
    features["real_price_basis"] = 0.0

    # Market cap dominance direction signal
    if global_data:
        mc_change = global_data.get("market_cap_change_percentage_24h_usd", 0)
        features["real_macro_trend_signal"] = float(np.sign(mc_change))
    else:
        features["real_macro_trend_signal"] = 0.0

    # Broadcast
    for col in ["real_price_basis", "real_macro_trend_signal"]:
        features[col] = features[col].iloc[0] if len(features) > 0 else 0.0

    return features


# ================================================================
# PUBLIC API
# ================================================================

def get_feature_names() -> list[str]:
    """Return all real feature column names (28 total)."""
    return (
        _funding_feature_names() +       # 8
        _oi_feature_names() +             # 4
        _sentiment_feature_names() +      # 5
        _market_structure_feature_names() +  # 5
        _onchain_feature_names() +        # 4
        ["real_price_basis", "real_macro_trend_signal"]  # 2
    )
