"""
multi_timeframe_features.py — Models Layer
Sprint 11: Cross-timeframe feature engineering.

Computes 28 features using 1h + 4h data (always available) and 1d
data (when collected — gracefully skipped if not yet available).

Features cover:
  - Trend alignment across timeframes (EMA direction agreement)
  - Higher-timeframe support/resistance levels
  - RSI and momentum divergence between timeframes
  - ATR volatility ratios
  - Volume confirmation

Called by: retrain_sprint11.py (training) and live_signal.py (inference)
Output: DataFrame with columns prefixed 'mtf_'
Location: src/models/multi_timeframe_features.py
"""

import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)

# Minimum rows needed for each timeframe
MIN_ROWS_4H = 30
MIN_ROWS_1D = 10


def compute_multi_timeframe_features(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Compute cross-timeframe features.

    Args:
        df_1h: 1h OHLCV DataFrame (columns: open, high, low, close, volume)
        df_4h: 4h OHLCV DataFrame
        df_1d: 1d OHLCV DataFrame — optional, skipped gracefully if None or too short

    Returns:
        DataFrame with mtf_ prefixed features, same length as df_1h.
        All NaN filled with 0.0 so it never breaks downstream.
    """
    features = pd.DataFrame(index=df_1h.index)

    # Always use 1h + 4h (these are always collected)
    use_4h = df_4h is not None and len(df_4h) >= MIN_ROWS_4H
    use_1d = df_1d is not None and len(df_1d) >= MIN_ROWS_1D

    if not use_4h:
        logger.warning(f"Not enough 4h data ({len(df_4h) if df_4h is not None else 0} rows), "
                       f"returning empty MTF features")
        return features

    try:
        features = _trend_alignment(features, df_1h, df_4h, df_1d if use_1d else None)
        features = _sr_levels(features, df_1h, df_4h)
        features = _momentum_divergence(features, df_1h, df_4h)
        features = _volatility_ratios(features, df_1h, df_4h)
        features = _volume_confirmation(features, df_1h, df_4h)
        features = _composite_scores(features)
        features = features.fillna(0.0)
        # Clip extreme values that could corrupt LightGBM training
        features = features.clip(-10.0, 10.0)
        logger.info(f"MTF features computed: {len(features.columns)} columns")

    except Exception as e:
        logger.error(f"MTF feature error: {e}")
        return pd.DataFrame(index=df_1h.index)

    return features


# ─── Trend Alignment ─────────────────────────────────────────────────────────

def _trend_alignment(
    features: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame = None,
) -> pd.DataFrame:
    """EMA direction agreement across timeframes."""

    ema_1h_20 = ta.trend.ema_indicator(df_1h["close"], window=20)
    ema_1h_50 = ta.trend.ema_indicator(df_1h["close"], window=50)
    dir_1h = np.sign(ema_1h_20 - ema_1h_50)

    ema_4h_20 = ta.trend.ema_indicator(df_4h["close"], window=20)
    ema_4h_50 = ta.trend.ema_indicator(df_4h["close"], window=50)
    dir_4h_raw = np.sign(ema_4h_20 - ema_4h_50)
    dir_4h = _upsample(dir_4h_raw, df_4h, df_1h)

    ema_4h_20_up = _upsample(ema_4h_20, df_4h, df_1h)

    # 1h vs 4h alignment
    features["mtf_1h_4h_aligned"] = (dir_1h.values == dir_4h.values).astype(float)

    # Price position vs 4h EMA
    features["mtf_price_vs_4h_ema"] = (
        (df_1h["close"].values - ema_4h_20_up.values)
        / (ema_4h_20_up.values.clip(1e-6) )
    )

    # MACD alignment
    macd_1h = ta.trend.macd_diff(df_1h["close"])
    macd_4h_raw = ta.trend.macd_diff(df_4h["close"])
    macd_4h = _upsample(macd_4h_raw, df_4h, df_1h)
    features["mtf_macd_alignment"] = (
        np.sign(macd_1h.values) + np.sign(macd_4h.values)
    )

    # ADX from 4h (trend strength)
    adx_4h_raw = ta.trend.adx(df_4h["high"], df_4h["low"], df_4h["close"], window=14)
    features["mtf_adx_4h"] = _upsample(adx_4h_raw, df_4h, df_1h).values

    # Trend alignment score: -2 to +2 (1h + 4h)
    features["mtf_trend_alignment"] = dir_1h.values + dir_4h.values

    # Add 1d if available (-3 to +3 total)
    if df_1d is not None:
        ema_1d_20 = ta.trend.ema_indicator(df_1d["close"], window=20)
        ema_1d_50 = ta.trend.ema_indicator(df_1d["close"], window=50)
        dir_1d_raw = np.sign(ema_1d_20 - ema_1d_50)
        dir_1d = _upsample(dir_1d_raw, df_1d, df_1h)
        features["mtf_trend_alignment"] = features["mtf_trend_alignment"] + dir_1d.values

        ema_1d_20_up = _upsample(ema_1d_20, df_1d, df_1h)
        features["mtf_price_vs_1d_ema"] = (
            (df_1h["close"].values - ema_1d_20_up.values)
            / (ema_1d_20_up.values.clip(1e-6))
        )
        features["mtf_all_aligned"] = (
            (dir_1h.values == dir_4h.values) &
            (dir_4h.values == dir_1d.values)
        ).astype(float)
    else:
        features["mtf_price_vs_1d_ema"] = 0.0
        features["mtf_all_aligned"] = features["mtf_1h_4h_aligned"]

    return features


# ─── Support / Resistance ─────────────────────────────────────────────────────

def _sr_levels(
    features: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
) -> pd.DataFrame:
    """4h rolling high/low as S/R reference."""

    high_4h_raw = df_4h["high"].rolling(window=20, min_periods=5).max()
    low_4h_raw  = df_4h["low"].rolling(window=20, min_periods=5).min()

    high_4h = _upsample(high_4h_raw, df_4h, df_1h)
    low_4h  = _upsample(low_4h_raw,  df_4h, df_1h)

    price = df_1h["close"].values
    range_4h = (high_4h.values - low_4h.values).clip(1e-6)

    features["mtf_dist_to_4h_resistance"] = (high_4h.values - price) / range_4h
    features["mtf_dist_to_4h_support"]    = (price - low_4h.values)  / range_4h
    features["mtf_position_in_4h_range"]  = (price - low_4h.values)  / range_4h

    return features


# ─── Momentum Divergence ─────────────────────────────────────────────────────

def _momentum_divergence(
    features: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
) -> pd.DataFrame:
    """RSI divergence between 1h and 4h."""

    rsi_1h = ta.momentum.rsi(df_1h["close"], window=14)
    rsi_4h_raw = ta.momentum.rsi(df_4h["close"], window=14)
    rsi_4h = _upsample(rsi_4h_raw, df_4h, df_1h)

    features["mtf_rsi_div_1h_4h"] = rsi_1h.values - rsi_4h.values
    features["mtf_rsi_4h"]        = rsi_4h.values

    # Stochastic divergence
    stoch_1h     = ta.momentum.stoch(df_1h["high"], df_1h["low"], df_1h["close"], window=14)
    stoch_4h_raw = ta.momentum.stoch(df_4h["high"], df_4h["low"], df_4h["close"], window=14)
    stoch_4h = _upsample(stoch_4h_raw, df_4h, df_1h)
    features["mtf_stoch_div_1h_4h"] = stoch_1h.values - stoch_4h.values

    return features


# ─── Volatility Ratios ────────────────────────────────────────────────────────

def _volatility_ratios(
    features: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
) -> pd.DataFrame:
    """ATR ratio between 1h and 4h."""

    atr_1h = ta.volatility.average_true_range(
        df_1h["high"], df_1h["low"], df_1h["close"], window=14
    )
    atr_4h_raw = ta.volatility.average_true_range(
        df_4h["high"], df_4h["low"], df_4h["close"], window=14
    )
    atr_4h = _upsample(atr_4h_raw, df_4h, df_1h)

    features["mtf_atr_ratio_1h_4h"] = atr_1h.values / (atr_4h.values.clip(1e-6))

    # BB width ratio
    bb_1h     = ta.volatility.bollinger_wband(df_1h["close"], window=20)
    bb_4h_raw = ta.volatility.bollinger_wband(df_4h["close"], window=20)
    bb_4h = _upsample(bb_4h_raw, df_4h, df_1h)
    features["mtf_bb_width_ratio"] = bb_1h.values / (bb_4h.values.clip(1e-6))

    # Volatility expanding (1h ATR rising vs 5 periods ago)
    atr_change = atr_1h.pct_change(periods=5).values
    features["mtf_vol_expanding"] = (atr_change > 0).astype(float)

    return features


# ─── Volume Confirmation ─────────────────────────────────────────────────────

def _volume_confirmation(
    features: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
) -> pd.DataFrame:
    """1h volume vs 4h average."""

    avg_hourly_4h_raw = df_4h["volume"].rolling(window=20, min_periods=5).mean() / 4.0
    avg_hourly_4h = _upsample(avg_hourly_4h_raw, df_4h, df_1h)

    features["mtf_vol_ratio_1h_vs_4h"] = (
        df_1h["volume"].values / (avg_hourly_4h.values.clip(1e-6))
    )

    # 4h volume trend (rising or falling)
    vol_sma     = df_4h["volume"].rolling(10, min_periods=3).mean()
    vol_sma_raw = (vol_sma - vol_sma.shift(5)) / (vol_sma.shift(5).clip(1e-6))
    features["mtf_vol_trend_4h"] = _upsample(vol_sma_raw, df_4h, df_1h).values

    return features


# ─── Composite Scores ────────────────────────────────────────────────────────

def _composite_scores(features: pd.DataFrame) -> pd.DataFrame:
    """Derived conviction and breakout scores."""

    trend = features.get("mtf_trend_alignment", pd.Series(0, index=features.index))
    macd  = features.get("mtf_macd_alignment",  pd.Series(0, index=features.index))
    # Normalize to [-1, +1]
    features["mtf_trend_conviction"] = (trend + macd) / 6.0

    vol_exp  = features.get("mtf_vol_expanding",     pd.Series(0, index=features.index))
    vol_high = (features.get("mtf_vol_ratio_1h_vs_4h",
                              pd.Series(1, index=features.index)) > 1.5).astype(float)
    aligned  = features.get("mtf_all_aligned",       pd.Series(0, index=features.index))
    features["mtf_breakout_score"] = (vol_exp + vol_high + aligned) / 3.0

    return features


# ─── Upsampling helper ───────────────────────────────────────────────────────

def _upsample(
    series: pd.Series,
    df_source: pd.DataFrame,
    df_target: pd.DataFrame,
) -> pd.Series:
    """
    Forward-fill a higher-timeframe series to match the 1h index.
    Falls back to positional broadcast when timestamps don't align.
    """
    try:
        if (isinstance(df_source.index, pd.DatetimeIndex) and
                isinstance(df_target.index, pd.DatetimeIndex)):
            up = series.reindex(df_target.index, method="ffill")
            up = up.ffill().bfill().fillna(0)
            return up
    except Exception:
        pass

    # Positional fallback
    ratio = max(1, len(df_target) // max(1, len(df_source)))
    vals  = series.values
    broad = np.repeat(vals, ratio)
    n = len(df_target)
    if len(broad) >= n:
        broad = broad[:n]
    else:
        broad = np.concatenate([broad, np.full(n - len(broad), broad[-1] if len(broad) else 0)])
    return pd.Series(broad, index=df_target.index)


def get_feature_names() -> list[str]:
    """All MTF feature column names — used for validation."""
    return [
        "mtf_1h_4h_aligned",
        "mtf_price_vs_4h_ema",
        "mtf_macd_alignment",
        "mtf_adx_4h",
        "mtf_trend_alignment",
        "mtf_price_vs_1d_ema",
        "mtf_all_aligned",
        "mtf_dist_to_4h_resistance",
        "mtf_dist_to_4h_support",
        "mtf_position_in_4h_range",
        "mtf_rsi_div_1h_4h",
        "mtf_rsi_4h",
        "mtf_stoch_div_1h_4h",
        "mtf_atr_ratio_1h_4h",
        "mtf_bb_width_ratio",
        "mtf_vol_expanding",
        "mtf_vol_ratio_1h_vs_4h",
        "mtf_vol_trend_4h",
        "mtf_trend_conviction",
        "mtf_breakout_score",
    ]
