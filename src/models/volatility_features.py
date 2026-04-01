"""
volatility_features.py — Models Layer
Sprint 6: Feature engineering for the Volatility Model.

Computes volatility-specific indicators DISTINCT from Trend (EMAs, ADX)
and Momentum (RSI, Stochastic, ROC). Focuses on how MUCH price moves.

Features (28 total):
  Range estimators, ATR-based, Bollinger dynamics, Historical vol,
  Realized vol, Vol clustering, Regime detection, Cross-asset.

Location: src/models/volatility_features.py
"""

import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class VolatilityFeatureEngineer:
    """
    Computes volatility-focused features from OHLCV data.
    Complementary to Trend (direction) and Momentum (speed).
    """

    def __init__(self) -> None:
        self._feature_names = [
            # Range estimators (3)
            "parkinson_vol", "garman_klass_vol", "rogers_satchell_vol",
            # ATR-based (5)
            "atr_14", "atr_7", "atr_ratio_7_14", "atr_percentile", "atr_regime",
            # Bollinger-based (5)
            "bb_width", "bb_width_change", "bb_pctb", "bb_squeeze", "bb_width_percentile",
            # Historical volatility (5)
            "hv_10", "hv_20", "hv_50", "hv_ratio_10_50", "vol_trend",
            # Realized volatility (3)
            "close_to_close_vol", "hl_range_avg", "intrabar_vol",
            # Volatility clustering (3)
            "vol_autocorr", "vol_of_vol", "garch_proxy",
            # Regime detection (3)
            "vol_zscore", "vol_breakout", "vol_compression",
            # Cross-asset (1)
            "volume_vol_corr",
        ]

    def get_feature_names(self) -> list:
        return self._feature_names.copy()

    def compute_all(self, df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
        logger.info(f"Computing volatility features for {len(df)} candles...")

        df = df.copy()
        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        opn    = df["open"]
        volume = df["volume"]
        log_ret = np.log(close / close.shift(1))

        # ── Range estimators ──────────────────────────────────
        hl_ratio = np.log(high / low)
        df["parkinson_vol"] = hl_ratio.rolling(20).apply(
            lambda x: np.sqrt((x**2).mean() / (4 * np.log(2))), raw=True
        )

        u = np.log(high / opn)
        d_val = np.log(low / opn)
        c = np.log(close / opn)
        gk_daily = 0.5 * (u - d_val)**2 - (2 * np.log(2) - 1) * c**2
        df["garman_klass_vol"] = gk_daily.rolling(20).mean().apply(np.sqrt)

        rs_daily = (
            np.log(high / close) * np.log(high / opn) +
            np.log(low / close) * np.log(low / opn)
        )
        df["rogers_satchell_vol"] = rs_daily.rolling(20).mean().apply(np.sqrt)

        # ── ATR-based ─────────────────────────────────────────
        df["atr_14"] = ta.volatility.average_true_range(high, low, close, window=14)
        df["atr_7"]  = ta.volatility.average_true_range(high, low, close, window=7)
        df["atr_ratio_7_14"] = df["atr_7"] / (df["atr_14"] + 1e-10)

        atr_14 = df["atr_14"]
        df["atr_percentile"] = atr_14.rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
        )

        atr_sma = atr_14.rolling(20).mean()
        df["atr_regime"] = np.where(
            atr_14 > atr_sma * 1.1, 1.0,
            np.where(atr_14 < atr_sma * 0.9, -1.0, 0.0)
        )

        # ── Bollinger-based ───────────────────────────────────
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        bb_upper = bb.bollinger_hband()
        bb_lower = bb.bollinger_lband()
        bb_mid   = bb.bollinger_mavg()

        df["bb_width"]        = (bb_upper - bb_lower) / (bb_mid + 1e-10)
        df["bb_width_change"] = df["bb_width"] - df["bb_width"].shift(5)
        df["bb_pctb"]         = bb.bollinger_pband()

        df["bb_squeeze"] = df["bb_width"].rolling(100).apply(
            lambda x: 1.0 if x.iloc[-1] < np.percentile(x, 20) else 0.0, raw=False
        )
        df["bb_width_percentile"] = df["bb_width"].rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
        )

        # ── Historical volatility ─────────────────────────────
        df["hv_10"] = log_ret.rolling(10).std() * np.sqrt(24)
        df["hv_20"] = log_ret.rolling(20).std() * np.sqrt(24)
        df["hv_50"] = log_ret.rolling(50).std() * np.sqrt(24)
        df["hv_ratio_10_50"] = df["hv_10"] / (df["hv_50"] + 1e-10)
        df["vol_trend"] = df["hv_20"] - df["hv_20"].shift(10)

        # ── Realized volatility ───────────────────────────────
        df["close_to_close_vol"] = log_ret.rolling(14).std()
        df["hl_range_avg"]       = ((high - low) / close).rolling(14).mean()
        df["intrabar_vol"]       = ((high - low) / opn).rolling(14).std()

        # ── Volatility clustering ─────────────────────────────
        abs_ret = log_ret.abs()
        df["vol_autocorr"] = abs_ret.rolling(30).apply(
            lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 1 else 0, raw=False
        )
        df["vol_of_vol"]  = df["hv_10"].rolling(20).std()
        df["garch_proxy"] = log_ret.ewm(span=20).var()

        # ── Regime detection ──────────────────────────────────
        hv_20 = df["hv_20"]
        hv_mean = hv_20.rolling(50).mean()
        hv_std  = hv_20.rolling(50).std()
        df["vol_zscore"] = (hv_20 - hv_mean) / (hv_std + 1e-10)

        df["vol_breakout"] = df["hv_10"].rolling(100).apply(
            lambda x: 1.0 if x.iloc[-1] > np.percentile(x, 90) else 0.0, raw=False
        )
        df["vol_compression"] = df["hv_10"] / (df["hv_50"] + 1e-10)

        # ── Cross-asset ───────────────────────────────────────
        vol_pct = volume.pct_change()
        df["volume_vol_corr"] = vol_pct.rolling(20).corr(abs_ret)

        if dropna:
            before = len(df)
            df.dropna(inplace=True)
            dropped = before - len(df)
            logger.info(f"Dropped {dropped} rows during volatility warmup. {len(df)} remaining.")

        logger.info(f"Volatility feature engineering complete — {len(self._feature_names)} features")
        return df