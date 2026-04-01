"""
sentiment_features.py — Models Layer
Sprint 8: Feature engineering for the Sentiment Model.

Market-implied sentiment features derived from price action.
Instead of relying on external APIs (CryptoPanic/FinBERT) which
may be blocked in China, we extract sentiment from the market's
own behavior — how participants are ACTING reveals more than
what they're SAYING.

Feature categories:
  - Fear/greed oscillator: volatility + momentum composite
  - Panic detection: sharp drops with volume spikes
  - FOMO detection: sharp rises with volume spikes
  - Extreme moves: z-scores of returns at multiple windows
  - Contrarian signals: mean reversion after extremes
  - Sentiment momentum: rate of change of sentiment proxies
  - Market stress: consecutive candle patterns, gap analysis

Features computed (28 total).

Location: src/models/sentiment_features.py
"""

import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class SentimentFeatureEngineer:
    """
    Computes market-implied sentiment features from OHLCV data.
    Captures fear, greed, panic, and FOMO through price behavior.
    """

    def __init__(self) -> None:
        self._feature_names = [
            # Fear/greed composite (4)
            "fear_greed_oscillator", "fear_greed_slope",
            "fear_greed_extreme", "fear_greed_regime",
            # Panic detection (4)
            "panic_score", "panic_volume", "consecutive_red",
            "drawdown_speed",
            # FOMO detection (4)
            "fomo_score", "fomo_volume", "consecutive_green",
            "rally_speed",
            # Extreme moves (4)
            "return_zscore_5", "return_zscore_20",
            "tail_risk_down", "tail_risk_up",
            # Contrarian signals (4)
            "mean_revert_signal", "exhaustion_signal",
            "capitulation_score", "euphoria_score",
            # Sentiment momentum (4)
            "sentiment_roc", "sentiment_accel",
            "sentiment_divergence", "sentiment_flip",
            # Market stress (4)
            "gap_frequency", "volatility_of_volatility",
            "range_expansion", "close_position_bias",
        ]

    def get_feature_names(self) -> list:
        return self._feature_names.copy()

    def compute_all(
        self, df: pd.DataFrame, dropna: bool = True
    ) -> pd.DataFrame:
        logger.info(f"Computing sentiment features for {len(df)} candles...")

        df = df.copy()
        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        opn    = df["open"]
        volume = df["volume"]

        log_ret = np.log(close / close.shift(1))

        # ── Fear/Greed Composite ──────────────────────────────
        # Combine volatility (fear) with momentum (greed)
        rsi = ta.momentum.rsi(close, window=14)
        hv  = log_ret.rolling(20).std() * np.sqrt(24 * 365)
        hv_norm = (hv - hv.rolling(50).mean()) / (hv.rolling(50).std() + 1e-10)

        # RSI normalized to -1..+1 (greed), inverted vol z-score (fear)
        rsi_norm = (rsi - 50) / 50  # -1 to +1
        fear_component = -hv_norm   # high vol = fear = negative
        greed_component = rsi_norm  # high RSI = greed = positive

        df["fear_greed_oscillator"] = (greed_component * 0.6 + fear_component * 0.4)
        df["fear_greed_slope"] = df["fear_greed_oscillator"] - df["fear_greed_oscillator"].shift(5)

        # Extreme: how far from neutral
        df["fear_greed_extreme"] = df["fear_greed_oscillator"].abs()

        # Regime: > 0.3 = greed, < -0.3 = fear, else neutral (encoded as 1, -1, 0)
        fg = df["fear_greed_oscillator"]
        df["fear_greed_regime"] = np.where(fg > 0.3, 1.0, np.where(fg < -0.3, -1.0, 0.0))

        # ── Panic Detection ───────────────────────────────────
        # Panic = large negative return + high volume
        vol_sma = volume.rolling(20).mean()
        vol_ratio = volume / (vol_sma + 1e-10)

        ret_5 = close.pct_change(5)
        df["panic_score"] = np.where(
            (ret_5 < -0.02) & (vol_ratio > 1.5),
            ret_5.abs() * vol_ratio,
            0.0
        )
        df["panic_volume"] = np.where(ret_5 < -0.01, vol_ratio, 0.0)

        # Consecutive red candles
        is_red = (close < opn).astype(float)
        df["consecutive_red"] = is_red.rolling(10).sum()

        # Drawdown speed: how fast price dropped from recent high
        rolling_high = high.rolling(20).max()
        drawdown = (close - rolling_high) / (rolling_high + 1e-10)
        df["drawdown_speed"] = drawdown - drawdown.shift(5)

        # ── FOMO Detection ────────────────────────────────────
        df["fomo_score"] = np.where(
            (ret_5 > 0.02) & (vol_ratio > 1.5),
            ret_5 * vol_ratio,
            0.0
        )
        df["fomo_volume"] = np.where(ret_5 > 0.01, vol_ratio, 0.0)

        # Consecutive green candles
        is_green = (close > opn).astype(float)
        df["consecutive_green"] = is_green.rolling(10).sum()

        # Rally speed: how fast price rose from recent low
        rolling_low = low.rolling(20).min()
        rally = (close - rolling_low) / (rolling_low + 1e-10)
        df["rally_speed"] = rally - rally.shift(5)

        # ── Extreme Moves ─────────────────────────────────────
        ret_mean_5  = log_ret.rolling(5).mean()
        ret_std_5   = log_ret.rolling(5).std()
        ret_mean_20 = log_ret.rolling(20).mean()
        ret_std_20  = log_ret.rolling(20).std()

        df["return_zscore_5"]  = (log_ret - ret_mean_5) / (ret_std_5 + 1e-10)
        df["return_zscore_20"] = (log_ret - ret_mean_20) / (ret_std_20 + 1e-10)

        # Tail risk: frequency of extreme returns
        df["tail_risk_down"] = (log_ret < log_ret.rolling(50).quantile(0.05)).rolling(20).mean()
        df["tail_risk_up"]   = (log_ret > log_ret.rolling(50).quantile(0.95)).rolling(20).mean()

        # ── Contrarian Signals ────────────────────────────────
        # Mean reversion: price far from mean tends to revert
        sma_50 = close.rolling(50).mean()
        dist_from_mean = (close - sma_50) / (sma_50 + 1e-10)
        df["mean_revert_signal"] = -dist_from_mean  # negative when far above = expect down

        # Exhaustion: slowing momentum after a run
        roc_5  = ta.momentum.roc(close, window=5)
        roc_20 = ta.momentum.roc(close, window=20)
        df["exhaustion_signal"] = np.where(
            (roc_20.abs() > 3) & (roc_5.abs() < 1),
            np.sign(roc_20) * -1,  # opposing direction
            0.0
        )

        # Capitulation: extreme fear + volume spike (potential bottom)
        df["capitulation_score"] = np.where(
            (df["fear_greed_oscillator"] < -0.5) & (vol_ratio > 2.0),
            vol_ratio * df["fear_greed_oscillator"].abs(),
            0.0
        )

        # Euphoria: extreme greed + volume spike (potential top)
        df["euphoria_score"] = np.where(
            (df["fear_greed_oscillator"] > 0.5) & (vol_ratio > 2.0),
            vol_ratio * df["fear_greed_oscillator"],
            0.0
        )

        # ── Sentiment Momentum ────────────────────────────────
        fg_osc = df["fear_greed_oscillator"]
        df["sentiment_roc"] = fg_osc - fg_osc.shift(5)
        df["sentiment_accel"] = df["sentiment_roc"] - df["sentiment_roc"].shift(5)

        # Sentiment-price divergence
        price_dir = np.sign(close.pct_change(10))
        sent_dir  = np.sign(fg_osc - fg_osc.shift(10))
        df["sentiment_divergence"] = (price_dir != sent_dir).astype(float)

        # Sentiment flip: recent regime change
        regime = df["fear_greed_regime"]
        df["sentiment_flip"] = (regime != regime.shift(1)).astype(float).rolling(10).sum()

        # ── Market Stress ─────────────────────────────────────
        # Gap frequency: how often does price gap from previous close
        gap = (opn - close.shift(1)).abs() / (close.shift(1) + 1e-10)
        df["gap_frequency"] = (gap > 0.005).astype(float).rolling(20).mean()

        # Volatility of volatility: unstable vol = stress
        hv_short = log_ret.rolling(10).std()
        df["volatility_of_volatility"] = hv_short.rolling(20).std() / (hv_short.rolling(20).mean() + 1e-10)

        # Range expansion: today's range vs average
        candle_range = (high - low) / (close + 1e-10)
        avg_range = candle_range.rolling(20).mean()
        df["range_expansion"] = candle_range / (avg_range + 1e-10)

        # Close position bias: where does close sit in the candle
        # 1.0 = closed at high (bullish), 0.0 = closed at low (bearish)
        df["close_position_bias"] = (
            ((close - low) / (high - low + 1e-10)).rolling(10).mean() * 2 - 1
        )

        if dropna:
            before = len(df)
            df.dropna(inplace=True)
            dropped = before - len(df)
            logger.info(
                f"Dropped {dropped} rows during sentiment indicator warmup. "
                f"{len(df)} rows remaining."
            )

        logger.info(
            f"Sentiment feature engineering complete — "
            f"{len(self._feature_names)} features"
        )

        return df