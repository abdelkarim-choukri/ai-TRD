"""
volume_features.py — Models Layer
Sprint 7: Feature engineering for the Volume Model.

Computes volume-specific indicators DISTINCT from Trend (EMAs),
Momentum (RSI/Stoch), and Volatility (ATR/BB/HV). Focuses on:
  - Volume profile: relative volume, volume trends, anomalies
  - Price-volume relationship: OBV dynamics, A/D line, MFI derivatives
  - VWAP: deviation, slope, mean reversion
  - Volume-price divergence: price up + volume down = weak move
  - Accumulation/Distribution patterns
  - Volume momentum: rate of change, acceleration

Features computed (26 total).

Location: src/models/volume_features.py
"""

import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class VolumeFeatureEngineer:
    """
    Computes volume-focused features from OHLCV data.
    Complementary to Trend, Momentum, and Volatility feature sets.
    """

    def __init__(self) -> None:
        self._feature_names = [
            # Volume profile (5)
            "vol_sma_ratio_10", "vol_sma_ratio_30",
            "vol_trend", "vol_roc_5", "vol_roc_10",
            # OBV dynamics (4)
            "obv_slope_5", "obv_slope_20", "obv_accel",
            "obv_divergence",
            # Accumulation/Distribution (3)
            "ad_line_slope", "ad_line_accel", "cmf_10",
            # VWAP features (4)
            "vwap", "vwap_deviation", "vwap_slope",
            "vwap_mean_revert",
            # Volume-price relationship (4)
            "vol_price_corr_10", "vol_price_corr_30",
            "price_vol_divergence", "buying_pressure",
            # Volume anomaly (3)
            "vol_zscore", "vol_spike", "vol_dry_up",
            # Volume momentum (3)
            "vol_momentum_5", "vol_accel", "vol_force",
        ]

    def get_feature_names(self) -> list:
        return self._feature_names.copy()

    def compute_all(
        self, df: pd.DataFrame, dropna: bool = True
    ) -> pd.DataFrame:
        """
        Computes all volume features from OHLCV data.
        """
        logger.info(f"Computing volume features for {len(df)} candles...")

        df = df.copy()
        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        opn    = df["open"]
        volume = df["volume"]

        # ── Volume profile ────────────────────────────────────
        vol_sma_10 = volume.rolling(10).mean()
        vol_sma_30 = volume.rolling(30).mean()

        # Relative volume: current vs average
        df["vol_sma_ratio_10"] = volume / (vol_sma_10 + 1e-10)
        df["vol_sma_ratio_30"] = volume / (vol_sma_30 + 1e-10)

        # Volume trend: slope of volume SMA
        df["vol_trend"] = (vol_sma_10 - vol_sma_10.shift(10)) / (vol_sma_10.shift(10) + 1e-10)

        # Volume rate of change
        df["vol_roc_5"]  = (volume - volume.shift(5)) / (volume.shift(5) + 1e-10)
        df["vol_roc_10"] = (volume - volume.shift(10)) / (volume.shift(10) + 1e-10)

        # ── OBV dynamics ──────────────────────────────────────
        obv = ta.volume.on_balance_volume(close, volume)

        # OBV slope at different windows
        df["obv_slope_5"]  = (obv - obv.shift(5)) / (obv.shift(5).abs() + 1e-10)
        df["obv_slope_20"] = (obv - obv.shift(20)) / (obv.shift(20).abs() + 1e-10)

        # OBV acceleration: change of slope
        obv_slope_short = obv - obv.shift(3)
        df["obv_accel"] = (obv_slope_short - obv_slope_short.shift(3)) / (obv_slope_short.shift(3).abs() + 1e-10)

        # OBV-price divergence: OBV moving opposite to price
        price_dir = np.sign(close - close.shift(5))
        obv_dir   = np.sign(obv - obv.shift(5))
        df["obv_divergence"] = (price_dir != obv_dir).astype(float)

        # ── Accumulation/Distribution ─────────────────────────
        ad = ta.volume.acc_dist_index(high, low, close, volume)
        ad_slope = ad - ad.shift(5)
        df["ad_line_slope"] = ad_slope / (ad.shift(5).abs() + 1e-10)
        df["ad_line_accel"] = (ad_slope - (ad.shift(5) - ad.shift(10))) / (
            (ad.shift(5) - ad.shift(10)).abs() + 1e-10
        )

        # Chaikin Money Flow (short window)
        df["cmf_10"] = ta.volume.chaikin_money_flow(
            high, low, close, volume, window=10
        )

        # ── VWAP features ─────────────────────────────────────
        # Rolling VWAP approximation (cumulative for session not available,
        # so we use rolling 20-period VWAP)
        typical_price = (high + low + close) / 3
        tp_vol = typical_price * volume
        df["vwap"] = tp_vol.rolling(20).sum() / (volume.rolling(20).sum() + 1e-10)

        # VWAP deviation: how far price is from VWAP (as %)
        df["vwap_deviation"] = (close - df["vwap"]) / (df["vwap"] + 1e-10)

        # VWAP slope
        df["vwap_slope"] = (df["vwap"] - df["vwap"].shift(5)) / (df["vwap"].shift(5) + 1e-10)

        # VWAP mean reversion signal
        vwap_dev_ma = df["vwap_deviation"].rolling(20).mean()
        df["vwap_mean_revert"] = vwap_dev_ma - df["vwap_deviation"]

        # ── Volume-price relationship ─────────────────────────
        log_ret = np.log(close / close.shift(1))
        log_vol = np.log(volume + 1)

        # Rolling correlation between price returns and volume
        df["vol_price_corr_10"] = log_ret.rolling(10).corr(log_vol)
        df["vol_price_corr_30"] = log_ret.rolling(30).corr(log_vol)

        # Price-volume divergence: price moving but volume declining
        price_change_5  = (close - close.shift(5)) / (close.shift(5) + 1e-10)
        volume_change_5 = (volume.rolling(5).mean() - volume.rolling(5).mean().shift(5)) / (
            volume.rolling(5).mean().shift(5) + 1e-10
        )
        df["price_vol_divergence"] = price_change_5 - volume_change_5

        # Buying pressure: (close - low) / (high - low)
        df["buying_pressure"] = (close - low) / (high - low + 1e-10)

        # ── Volume anomaly detection ──────────────────────────
        vol_mean_50 = volume.rolling(50).mean()
        vol_std_50  = volume.rolling(50).std()

        # Z-score of current volume
        df["vol_zscore"] = (volume - vol_mean_50) / (vol_std_50 + 1e-10)

        # Volume spike: binary flag for > 2 std above mean
        df["vol_spike"] = (df["vol_zscore"] > 2.0).astype(float)

        # Volume dry-up: binary flag for < -1 std below mean
        df["vol_dry_up"] = (df["vol_zscore"] < -1.0).astype(float)

        # ── Volume momentum ───────────────────────────────────
        # Volume momentum: smoothed rate of change
        vol_smooth = volume.rolling(5).mean()
        df["vol_momentum_5"] = (vol_smooth - vol_smooth.shift(5)) / (vol_smooth.shift(5) + 1e-10)

        # Volume acceleration
        vol_mom = vol_smooth - vol_smooth.shift(3)
        df["vol_accel"] = (vol_mom - vol_mom.shift(3)) / (vol_mom.shift(3).abs() + 1e-10)

        # Force index: price change × volume (normalized)
        force = (close - close.shift(1)) * volume
        force_ma = force.rolling(13).mean()
        df["vol_force"] = force_ma / (force_ma.rolling(50).std() + 1e-10)

        if dropna:
            before = len(df)
            df.dropna(inplace=True)
            dropped = before - len(df)
            logger.info(
                f"Dropped {dropped} rows during volume indicator warmup. "
                f"{len(df)} rows remaining."
            )

        logger.info(
            f"Volume feature engineering complete — "
            f"{len(self._feature_names)} features"
        )

        return df