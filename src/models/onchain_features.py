"""
onchain_features.py — Models Layer
Sprint 9: Feature engineering for the On-Chain Model.

Market-derived proxies for on-chain behavior:
  - Funding rate proxy: premium/discount from moving averages
  - Liquidation cascade: sharp moves with volume acceleration
  - Whale activity: large candle bodies with unusual volume
  - Accumulation/distribution phases: compression + volume patterns
  - Network stress: consecutive extreme moves, gap clustering
  - Supply/demand zones: high-volume price levels

Features computed (24 total).
Location: src/models/onchain_features.py
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class OnChainFeatureEngineer:
    def __init__(self):
        self._feature_names = [
            "funding_proxy", "funding_proxy_ma", "funding_trend", "funding_extreme",
            "liquidation_down", "liquidation_up", "cascade_intensity", "cascade_recovery",
            "whale_buy_signal", "whale_sell_signal", "whale_activity_index", "smart_money_flow",
            "accumulation_score", "distribution_score", "phase_duration", "phase_intensity",
            "stress_index", "consecutive_extremes", "gap_cluster", "recovery_speed",
            "demand_zone_proximity", "supply_zone_proximity", "zone_strength", "breakout_potential",
        ]

    def get_feature_names(self):
        return self._feature_names.copy()

    def compute_all(self, df, dropna=True):
        logger.info(f"Computing on-chain features for {len(df)} candles...")
        df = df.copy()
        close, high, low, opn, volume = df["close"], df["high"], df["low"], df["open"], df["volume"]
        log_ret = np.log(close / close.shift(1))

        # Funding rate proxy
        ema_20 = close.ewm(span=20).mean()
        df["funding_proxy"] = (close - ema_20) / (ema_20 + 1e-10) * 100
        df["funding_proxy_ma"] = df["funding_proxy"].rolling(10).mean()
        df["funding_trend"] = df["funding_proxy"] - df["funding_proxy"].shift(10)
        fp_mean = df["funding_proxy"].rolling(50).mean()
        fp_std = df["funding_proxy"].rolling(50).std()
        df["funding_extreme"] = (df["funding_proxy"] - fp_mean) / (fp_std + 1e-10)

        # Liquidation cascade
        vol_sma = volume.rolling(20).mean()
        vol_ratio = volume / (vol_sma + 1e-10)
        ret_1 = close.pct_change(1)
        df["liquidation_down"] = np.where((ret_1 < -0.015) & (vol_ratio > 2.0), ret_1.abs() * vol_ratio, 0.0)
        df["liquidation_up"] = np.where((ret_1 > 0.015) & (vol_ratio > 2.0), ret_1 * vol_ratio, 0.0)
        df["cascade_intensity"] = df["liquidation_down"].rolling(10).sum() + df["liquidation_up"].rolling(10).sum()
        cascade_event = (df["liquidation_down"] + df["liquidation_up"]) > 0
        post_ret = ret_1.shift(-3).rolling(3).sum()
        df["cascade_recovery"] = np.where(cascade_event.shift(3).fillna(False), post_ret, 0.0)

        # Whale activity
        body_size = (close - opn).abs()
        avg_body = body_size.rolling(20).mean()
        body_ratio = body_size / (avg_body + 1e-10)
        df["whale_buy_signal"] = np.where((close > opn) & (body_ratio > 2.0) & (vol_ratio > 1.5), body_ratio * vol_ratio, 0.0)
        df["whale_sell_signal"] = np.where((close < opn) & (body_ratio > 2.0) & (vol_ratio > 1.5), body_ratio * vol_ratio, 0.0)
        df["whale_activity_index"] = df["whale_buy_signal"].rolling(20).sum() + df["whale_sell_signal"].rolling(20).sum()
        df["smart_money_flow"] = (df["whale_buy_signal"] - df["whale_sell_signal"]).rolling(20).sum()

        # Accumulation/Distribution phase
        pr_20 = (high.rolling(20).max() - low.rolling(20).min()) / (close + 1e-10)
        pr_50 = (high.rolling(50).max() - low.rolling(50).min()) / (close + 1e-10)
        rr = pr_20 / (pr_50 + 1e-10)
        cp = (close - low.rolling(20).min()) / (high.rolling(20).max() - low.rolling(20).min() + 1e-10)
        df["accumulation_score"] = np.where((rr < 0.6) & (vol_ratio > 0.8) & (cp < 0.4), (1 - rr) * vol_ratio, 0.0)
        df["distribution_score"] = np.where((rr < 0.6) & (vol_ratio > 0.8) & (cp > 0.6), (1 - rr) * vol_ratio, 0.0)
        df["phase_duration"] = (df["accumulation_score"] > 0).astype(float).rolling(30).sum() + (df["distribution_score"] > 0).astype(float).rolling(30).sum()
        df["phase_intensity"] = df["accumulation_score"] - df["distribution_score"]

        # Network stress
        ext_thresh = log_ret.rolling(50).std() * 2
        is_ext = log_ret.abs() > ext_thresh
        df["stress_index"] = is_ext.rolling(20).mean().astype(float)
        df["consecutive_extremes"] = is_ext.astype(float).rolling(5).sum()
        gap = (opn - close.shift(1)).abs() / (close.shift(1) + 1e-10)
        df["gap_cluster"] = (gap > 0.003).astype(float).rolling(20).mean()
        stress_high = df["stress_index"] > df["stress_index"].rolling(50).quantile(0.8)
        df["recovery_speed"] = np.where(stress_high.shift(5).fillna(False), -log_ret.rolling(5).mean(), 0.0)

        # Supply/demand zones
        rl20, rh20 = low.rolling(20).min(), high.rolling(20).max()
        df["demand_zone_proximity"] = 1 - ((close - rl20) / (close + 1e-10)).clip(0, 1)
        df["supply_zone_proximity"] = 1 - ((rh20 - close) / (close + 1e-10)).clip(0, 1)
        vol_lows = volume * (close <= rl20 * 1.005).astype(float)
        vol_highs = volume * (close >= rh20 * 0.995).astype(float)
        df["zone_strength"] = (vol_lows.rolling(20).sum() + vol_highs.rolling(20).sum()) / (volume.rolling(20).sum() + 1e-10)
        df["breakout_potential"] = (df["demand_zone_proximity"] + df["supply_zone_proximity"]) * (1 - rr)

        if dropna:
            before = len(df)
            df.dropna(inplace=True)
            logger.info(f"Dropped {before - len(df)} rows during on-chain warmup. {len(df)} remaining.")

        logger.info(f"On-chain feature engineering complete — {len(self._feature_names)} features")
        return df