"""
features.py — Models Layer
Computes technical indicator features from OHLCV data.
These features are the inputs to the Trend Model and all other specialist models.
Uses the 'ta' library (Technical Analysis) as replacement for pandas-ta.
Location: src/models/features.py
"""

import asyncio
import logging
import pandas as pd
import numpy as np
import ta
from typing import Optional

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Computes all technical indicator features from raw OHLCV data.
    Each method adds a specific category of features to the DataFrame.
    Call compute_all() to get the full feature set ready for model input.
    """

    def add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds trend indicators — detect direction and strength of price movement.

        Indicators added:
        - EMA (Exponential Moving Average) 9, 21, 50, 200 — smoothed price averages
        - MACD (Moving Average Convergence Divergence) — momentum of trend
        - ADX (Average Directional Index) — strength of trend (0-100)
        - EMA crossover signals — when fast EMA crosses slow EMA
        """
        # EMA — puts more weight on recent prices than simple moving average
        df["ema_9"]   = ta.trend.EMAIndicator(df["close"], window=9).ema_indicator()
        df["ema_21"]  = ta.trend.EMAIndicator(df["close"], window=21).ema_indicator()
        df["ema_50"]  = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
        df["ema_200"] = ta.trend.EMAIndicator(df["close"], window=200).ema_indicator()

        # MACD — difference between 12-period and 26-period EMA
        macd = ta.trend.MACD(df["close"])
        df["macd"]        = macd.macd()           # MACD line
        df["macd_signal"] = macd.macd_signal()    # 9-period EMA of MACD line
        df["macd_hist"]   = macd.macd_diff()      # Histogram = MACD - Signal

        # ADX — measures trend strength regardless of direction
        adx = ta.trend.ADXIndicator(df["high"], df["low"], df["close"])
        df["adx"]     = adx.adx()       # Trend strength (>25 = strong trend)
        df["adx_pos"] = adx.adx_pos()   # Positive directional movement
        df["adx_neg"] = adx.adx_neg()   # Negative directional movement

        # EMA crossover signals
        # 1 = fast EMA above slow EMA (bullish), -1 = fast below slow (bearish)
        df["ema_cross_9_21"]  = np.where(df["ema_9"]  > df["ema_21"],  1, -1)
        df["ema_cross_21_50"] = np.where(df["ema_21"] > df["ema_50"],  1, -1)
        df["ema_cross_50_200"]= np.where(df["ema_50"] > df["ema_200"], 1, -1)

        return df

    def add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds momentum indicators — detect speed and strength of price moves.

        Indicators added:
        - RSI (Relative Strength Index) — overbought/oversold (0-100)
        - Stochastic RSI — RSI of RSI, more sensitive
        - Rate of Change — percentage price change over N periods
        - Williams %R — momentum oscillator similar to Stochastic
        """
        # RSI — above 70 = overbought, below 30 = oversold
        df["rsi_14"] = ta.momentum.RSIIndicator(
            df["close"], window=14
        ).rsi()

        # Stochastic RSI — normalises RSI between 0 and 1
        stoch_rsi = ta.momentum.StochRSIIndicator(df["close"])
        df["stoch_rsi_k"] = stoch_rsi.stochrsi_k()
        df["stoch_rsi_d"] = stoch_rsi.stochrsi_d()

        # Rate of Change — how much price changed over last N candles (%)
        df["roc_9"]  = ta.momentum.ROCIndicator(df["close"], window=9).roc()
        df["roc_21"] = ta.momentum.ROCIndicator(df["close"], window=21).roc()

        # Williams %R — similar to RSI, ranges from -100 to 0
        df["williams_r"] = ta.momentum.WilliamsRIndicator(
            df["high"], df["low"], df["close"]
        ).williams_r()

        return df

    def add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds volatility indicators — detect how much price is moving.

        Indicators added:
        - ATR (Average True Range) — average size of price candles
        - Bollinger Bands — price envelope based on standard deviation
        - Historical Volatility — rolling standard deviation of returns
        """
        # ATR — average size of candles, higher = more volatile
        df["atr_14"] = ta.volatility.AverageTrueRange(
            df["high"], df["low"], df["close"], window=14
        ).average_true_range()

        # Bollinger Bands — upper/lower bands 2 std deviations from 20-period MA
        bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
        df["bb_upper"]  = bb.bollinger_hband()
        df["bb_middle"] = bb.bollinger_mavg()
        df["bb_lower"]  = bb.bollinger_lband()
        df["bb_width"]  = bb.bollinger_wband()  # Band width — higher = more volatile
        df["bb_pct"]    = bb.bollinger_pband()  # Where price sits within bands (0-1)

        # Historical volatility — rolling std of log returns
        log_returns = np.log(df["close"] / df["close"].shift(1))
        df["hist_vol_20"] = log_returns.rolling(window=20).std() * np.sqrt(24)

        return df

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds volume indicators — detect buying/selling pressure.

        Indicators added:
        - OBV (On-Balance Volume) — cumulative volume direction
        - Volume SMA — average volume over 20 periods
        - Volume ratio — current volume vs average (z-score)
        - VWAP deviation — how far price is from volume-weighted average
        """
        # OBV — adds volume on up candles, subtracts on down candles
        df["obv"] = ta.volume.OnBalanceVolumeIndicator(
            df["close"], df["volume"]
        ).on_balance_volume()

        # Volume moving average — baseline for comparison
        df["volume_sma_20"] = df["volume"].rolling(window=20).mean()

        # Volume ratio — is current volume above or below average?
        # > 1.5 = high volume, < 0.5 = low volume
        df["volume_ratio"] = df["volume"] / df["volume_sma_20"]

        # Volume z-score — number of standard deviations from mean
        vol_std = df["volume"].rolling(window=20).std()
        df["volume_zscore"] = (
            df["volume"] - df["volume_sma_20"]
        ) / vol_std

        # Price * Volume — measures money flow
        df["price_volume"] = df["close"] * df["volume"]

        return df

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds price-derived features — patterns in raw price data.

        Features added:
        - Returns — percentage price changes over different periods
        - Price position — where close sits relative to high/low range
        - Candle body ratio — proportion of candle that is body vs wick
        - Gap — difference between open and previous close
        """
        # Percentage returns over N periods
        df["return_1"]  = df["close"].pct_change(1)
        df["return_3"]  = df["close"].pct_change(3)
        df["return_6"]  = df["close"].pct_change(6)
        df["return_12"] = df["close"].pct_change(12)
        df["return_24"] = df["close"].pct_change(24)

        # Price position — 0 = at low, 1 = at high
        price_range = df["high"] - df["low"]
        df["price_position"] = (
            df["close"] - df["low"]
        ) / price_range.replace(0, np.nan)

        # Candle body ratio — large body = strong directional move
        body = abs(df["close"] - df["open"])
        df["candle_body_ratio"] = body / price_range.replace(0, np.nan)

        # Distance from EMAs as percentage — how extended is price?
        df["dist_ema_21"]  = (df["close"] - df["ema_21"])  / df["ema_21"]
        df["dist_ema_50"]  = (df["close"] - df["ema_50"])  / df["ema_50"]
        df["dist_ema_200"] = (df["close"] - df["ema_200"]) / df["ema_200"]

        return df

    def compute_all(
        self,
        df: pd.DataFrame,
        dropna: bool = True
    ) -> pd.DataFrame:
        """
        Runs all feature groups in the correct order.
        Trend features must run first because price features
        depend on EMAs computed in add_trend_features().

        Args:
            df: Raw OHLCV DataFrame with open/high/low/close/volume columns
            dropna: Drop rows with NaN values (caused by indicator warmup periods)

        Returns:
            DataFrame with all features added — ready for model input
        """
        logger.info(f"Computing features for {len(df)} candles...")

        df = df.copy()  # Never modify the original DataFrame
        df = self.add_trend_features(df)
        df = self.add_momentum_features(df)
        df = self.add_volatility_features(df)
        df = self.add_volume_features(df)
        df = self.add_price_features(df)

        if dropna:
            before = len(df)
            df = df.dropna()
            dropped = before - len(df)
            logger.info(
                f"Dropped {dropped} rows during indicator warmup. "
                f"{len(df)} rows remaining."
            )

        logger.info(f"Feature engineering complete — {len(df.columns)} features")
        return df

    def get_feature_names(self) -> list[str]:
        """
        Returns the list of all feature column names.
        Used by the model to select only feature columns from the DataFrame.
        """
        return [
            # Trend
            "ema_9", "ema_21", "ema_50", "ema_200",
            "macd", "macd_signal", "macd_hist",
            "adx", "adx_pos", "adx_neg",
            "ema_cross_9_21", "ema_cross_21_50", "ema_cross_50_200",
            # Momentum
            "rsi_14", "stoch_rsi_k", "stoch_rsi_d",
            "roc_9", "roc_21", "williams_r",
            # Volatility
            "atr_14", "bb_upper", "bb_middle", "bb_lower",
            "bb_width", "bb_pct", "hist_vol_20",
            # Volume
            "obv", "volume_sma_20", "volume_ratio",
            "volume_zscore", "price_volume",
            # Price
            "return_1", "return_3", "return_6", "return_12", "return_24",
            "price_position", "candle_body_ratio",
            "dist_ema_21", "dist_ema_50", "dist_ema_200",
        ]


async def main() -> None:
    """
    Day 8 verification — compute features on live BTC/USDT data
    and confirm all indicators calculate correctly.
    """
    import sys
import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

    import logging
    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    from src.data.database import Database

    db = Database()
    await db.connect()

    # Load BTC/USDT 1h data from TimescaleDB
    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=500)
    print(f"\nLoaded {len(df)} candles from TimescaleDB")

    # Compute all features
    fe = FeatureEngineer()
    df_features = fe.compute_all(df)

    print(f"\nFeature matrix shape: {df_features.shape}")
    print(f"Features computed: {len(fe.get_feature_names())}")

    print("\n--- Sample feature values (last 3 rows) ---")
    feature_cols = [
        "close", "ema_21", "ema_50", "macd",
        "rsi_14", "adx", "atr_14", "bb_width",
        "volume_ratio", "return_1"
    ]
    print(df_features[feature_cols].tail(3).to_string())

    print("\n--- Feature statistics ---")
    print(df_features[fe.get_feature_names()].describe().round(4).to_string())

    # Check for any remaining NaN values
    nan_cols = df_features[fe.get_feature_names()].isnull().sum()
    nan_cols = nan_cols[nan_cols > 0]
    if len(nan_cols) == 0:
        print("\n✅ No NaN values — all features computed cleanly")
    else:
        print(f"\n⚠️  NaN found in: {nan_cols.to_dict()}")

    print("\n✅ Day 8 complete — feature engineering working")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())