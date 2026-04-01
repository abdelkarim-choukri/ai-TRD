"""
momentum_features.py — Models Layer
Sprint 5: Feature engineering for the Momentum Model.

Computes momentum-specific indicators that are DISTINCT from
the Trend Model's features. While the Trend Model focuses on
EMAs, ADX, and Bollinger Bands, this focuses on oscillators
and rate-of-change indicators.

Features computed (30 total):
  Oscillators:     RSI(14), RSI(7), Stochastic %K/%D, CCI(20), Williams %R(14)
  Rate of change:  ROC(5), ROC(10), ROC(20), Momentum(10), Momentum(20)
  Flow:            MFI(14), CMF(20), OBV slope
  MACD momentum:   MACD histogram, histogram slope, histogram acceleration
  RSI derivatives: RSI slope, RSI acceleration, RSI distance from 50
  Stoch derivatives: Stoch %K-%D spread, Stoch slope
  Composite:       Momentum z-score, oscillator consensus
  Volatility-adj:  RSI/ATR ratio, momentum/volatility ratio

Location: src/models/momentum_features.py
"""

import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class MomentumFeatureEngineer:
    """
    Computes momentum-focused features from OHLCV data.
    Designed to be complementary to (not overlapping with) the
    Trend Model's FeatureEngineer.
    """

    def __init__(self) -> None:
        self._feature_names = [
            # Oscillators (6)
            "rsi_14", "rsi_7", "stoch_k", "stoch_d", "cci_20", "williams_r",
            # Rate of change (5)
            "roc_5", "roc_10", "roc_20", "momentum_10", "momentum_20",
            # Flow indicators (3)
            "mfi_14", "cmf_20", "obv_slope",
            # MACD momentum (3)
            "macd_hist", "macd_hist_slope", "macd_hist_accel",
            # RSI derivatives (3)
            "rsi_slope", "rsi_accel", "rsi_dist_50",
            # Stochastic derivatives (2)
            "stoch_kd_spread", "stoch_k_slope",
            # Composite (3)
            "momentum_zscore", "oscillator_consensus", "momentum_vol_ratio",
            # Cross signals (3)
            "rsi_oversold", "rsi_overbought", "stoch_cross",
            # Volatility-adjusted (2)
            "rsi_atr_ratio", "roc_atr_ratio",
        ]

    def get_feature_names(self) -> list:
        """Returns list of feature column names."""
        return self._feature_names.copy()

    def compute_all(
        self, df: pd.DataFrame, dropna: bool = True
    ) -> pd.DataFrame:
        """
        Computes all momentum features from OHLCV data.

        Args:
            df:     DataFrame with columns: open, high, low, close, volume
            dropna: If True, drops rows with NaN from indicator warmup

        Returns:
            DataFrame with original columns + all momentum features
        """
        logger.info(f"Computing momentum features for {len(df)} candles...")

        df = df.copy()
        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        volume = df["volume"]

        # ── Oscillators ───────────────────────────────────────
        df["rsi_14"]     = ta.momentum.rsi(close, window=14)
        df["rsi_7"]      = ta.momentum.rsi(close, window=7)

        stoch            = ta.momentum.StochasticOscillator(
            high, low, close, window=14, smooth_window=3
        )
        df["stoch_k"]    = stoch.stoch()
        df["stoch_d"]    = stoch.stoch_signal()

        df["cci_20"]     = ta.trend.cci(high, low, close, window=20)
        df["williams_r"] = ta.momentum.williams_r(high, low, close, lbp=14)

        # ── Rate of change ────────────────────────────────────
        df["roc_5"]       = ta.momentum.roc(close, window=5)
        df["roc_10"]      = ta.momentum.roc(close, window=10)
        df["roc_20"]      = ta.momentum.roc(close, window=20)
        df["momentum_10"] = close - close.shift(10)
        df["momentum_20"] = close - close.shift(20)

        # ── Flow indicators ───────────────────────────────────
        df["mfi_14"]   = ta.volume.money_flow_index(
            high, low, close, volume, window=14
        )
        df["cmf_20"]   = ta.volume.chaikin_money_flow(
            high, low, close, volume, window=20
        )
        obv            = ta.volume.on_balance_volume(close, volume)
        df["obv_slope"] = (obv - obv.shift(5)) / (obv.shift(5).abs() + 1e-10)

        # ── MACD momentum ────────────────────────────────────
        macd_ind        = ta.trend.MACD(close)
        df["macd_hist"] = macd_ind.macd_diff()
        hist            = df["macd_hist"]
        df["macd_hist_slope"] = hist - hist.shift(1)
        df["macd_hist_accel"] = df["macd_hist_slope"] - df["macd_hist_slope"].shift(1)

        # ── RSI derivatives ───────────────────────────────────
        rsi = df["rsi_14"]
        df["rsi_slope"]   = rsi - rsi.shift(3)
        df["rsi_accel"]   = df["rsi_slope"] - df["rsi_slope"].shift(3)
        df["rsi_dist_50"] = rsi - 50.0

        # ── Stochastic derivatives ────────────────────────────
        df["stoch_kd_spread"] = df["stoch_k"] - df["stoch_d"]
        df["stoch_k_slope"]   = df["stoch_k"] - df["stoch_k"].shift(3)

        # ── Composite indicators ──────────────────────────────
        # Momentum z-score: normalized ROC over rolling window
        roc_10 = df["roc_10"]
        roc_mean = roc_10.rolling(50).mean()
        roc_std  = roc_10.rolling(50).std()
        df["momentum_zscore"] = (roc_10 - roc_mean) / (roc_std + 1e-10)

        # Oscillator consensus: how many oscillators agree on direction
        bullish_count = (
            (df["rsi_14"] > 50).astype(float) +
            (df["stoch_k"] > 50).astype(float) +
            (df["cci_20"] > 0).astype(float) +
            (df["williams_r"] > -50).astype(float) +
            (df["mfi_14"] > 50).astype(float) +
            (df["roc_10"] > 0).astype(float)
        )
        df["oscillator_consensus"] = (bullish_count / 6.0) * 2 - 1  # -1 to +1

        # Momentum / volatility ratio
        atr = ta.volatility.average_true_range(high, low, close, window=14)
        df["momentum_vol_ratio"] = df["momentum_10"].abs() / (atr + 1e-10)

        # ── Cross signals (binary features) ───────────────────
        df["rsi_oversold"]  = (df["rsi_14"] < 30).astype(float)
        df["rsi_overbought"] = (df["rsi_14"] > 70).astype(float)
        df["stoch_cross"]   = (
            (df["stoch_k"] > df["stoch_d"]).astype(float) -
            (df["stoch_k"].shift(1) > df["stoch_d"].shift(1)).astype(float)
        )

        # ── Volatility-adjusted ───────────────────────────────
        df["rsi_atr_ratio"] = df["rsi_14"] / (atr / close * 100 + 1e-10)
        df["roc_atr_ratio"] = df["roc_10"].abs() / (atr / close * 100 + 1e-10)

        if dropna:
            before = len(df)
            df.dropna(inplace=True)
            dropped = before - len(df)
            logger.info(
                f"Dropped {dropped} rows during momentum indicator warmup. "
                f"{len(df)} rows remaining."
            )

        logger.info(
            f"Momentum feature engineering complete — "
            f"{len(self._feature_names)} features"
        )

        return df