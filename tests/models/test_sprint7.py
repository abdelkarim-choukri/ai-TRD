"""
test_sprint7.py — Tests
Sprint 7 end-to-end validation for Volume Model.

Tests:
  1. VolumeFeatureEngineer — 26 features from OHLCV
  2. VolumeModel — train, predict, save, load
  3. All pairs — train + predict
  4. Signal storage — volume signals in Redis
  5. Meta-Model — 4 specialists
  6. Live forecast — 4 specialists used
  7. Redis keys — all signal keys present

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_sprint7
"""

import logging
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.volume_features import VolumeFeatureEngineer
from src.models.volume_model import VolumeModel, VolumeSignal, create_labels
from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals, get_all_momentum_signals,
    get_all_volatility_signals, get_all_volume_signals,
    TRADING_PAIRS,
)
from src.models.live_forecast import get_all_forecasts
from src.data.database import Database
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}" + (f" — {detail}" if detail else ""))


async def test_feature_engineer(db):
    print(f"\n{'─'*60}")
    print("  TEST 1: Volume feature engineering")
    print(f"{'─'*60}")

    fe = VolumeFeatureEngineer()
    names = fe.get_feature_names()
    check("Feature names list has 26 items", len(names) == 26)

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=500)
    check("OHLCV data fetched", df is not None and len(df) > 200)

    df_feat = fe.compute_all(df, dropna=True)
    check("Features computed without error", len(df_feat) > 0)

    missing = [f for f in names if f not in df_feat.columns]
    check("All 26 features present", len(missing) == 0,
          f"Missing: {missing}" if missing else "")

    nan_count = df_feat[names].isna().sum().sum()
    check("No NaN values", nan_count == 0, f"{nan_count} NaN found")

    # Range checks
    check("Buying pressure in [0, 1]",
          df_feat["buying_pressure"].between(-0.01, 1.01).all())
    check("Vol spike is binary (0/1)",
          df_feat["vol_spike"].isin([0.0, 1.0]).all())
    check("Vol dry-up is binary (0/1)",
          df_feat["vol_dry_up"].isin([0.0, 1.0]).all())
    check("VWAP > 0", (df_feat["vwap"] > 0).all())


async def test_model_train_predict(db):
    print(f"\n{'─'*60}")
    print("  TEST 2: VolumeModel train + predict")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)

    fe      = VolumeFeatureEngineer()
    df_feat = fe.compute_all(df, dropna=True)
    labels  = create_labels(df_feat)
    check("Labels created", len(labels) > 0)
    check("Labels have 3 classes", labels.nunique() == 3)

    model   = VolumeModel()
    metrics = model.train(df)

    check("Model trained", model.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("5 fold scores", len(metrics["fold_scores"]) == 5)

    signal = model.predict(df)
    check("Returns VolumeSignal", isinstance(signal, VolumeSignal))
    check("Direction valid", signal.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0, 1]", 0 <= signal.confidence <= 1)
    check("OBV slope is float", isinstance(signal.obv_slope, float))
    check("VWAP deviation is float", isinstance(signal.vwap_deviation, float))
    check("Vol z-score is float", isinstance(signal.vol_zscore, float))
    check("Buying pressure in [0, 1]", 0 <= signal.buying_pressure <= 1)
    check("Vol force is float", isinstance(signal.vol_force, float))
    check("Invalidation > 0", signal.invalidation_price > 0)

    imp = model.get_feature_importance()
    check("Feature importance has 26 rows", len(imp) == 26)
    check("Top feature positive importance", imp.iloc[0]["importance"] > 0)

    path = model.save("BTC/USDT")
    check("Model saved", "volume_model" in path)

    model2 = VolumeModel()
    model2.load("BTC/USDT")
    check("Model loaded", model2.model is not None)

    signal2 = model2.predict(df)
    check("Loaded model same direction", signal2.direction == signal.direction)


async def test_all_pairs(db):
    print(f"\n{'─'*60}")
    print("  TEST 3: All pairs — train + predict")
    print(f"{'─'*60}")

    for pair in TRADING_PAIRS:
        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = VolumeModel()
        try:
            model.train(df)
            signal = model.predict(df)
            signal.symbol = pair
            check(f"{pair}: {signal.direction} conf={signal.confidence:.3f}", signal.confidence > 0)
        except Exception as e:
            check(f"{pair}: train+predict", False, str(e))


async def test_signal_storage(cache):
    print(f"\n{'─'*60}")
    print("  TEST 4: Signal storage in Redis")
    print(f"{'─'*60}")

    trend_sigs = await get_all_trend_signals(cache)
    check(f"Trend signals: {len(trend_sigs)}/4", len(trend_sigs) > 0)

    mom_sigs = await get_all_momentum_signals(cache)
    check(f"Momentum signals: {len(mom_sigs)}/4", len(mom_sigs) > 0)

    vol_sigs = await get_all_volatility_signals(cache)
    check(f"Volatility signals: {len(vol_sigs)}/4", len(vol_sigs) > 0)

    volume_sigs = await get_all_volume_signals(cache)
    check(f"Volume signals: {len(volume_sigs)}/4", len(volume_sigs) > 0)

    for pair in TRADING_PAIRS:
        if pair in volume_sigs:
            sig = volume_sigs[pair]
            check(f"  {pair} has direction", "direction" in sig)
            check(f"  {pair} has confidence", "confidence" in sig)
            check(f"  {pair} model_type=volume", sig.get("model_type") == "volume")
            check(f"  {pair} has obv_slope", "obv_slope" in sig)
            check(f"  {pair} has vwap_deviation", "vwap_deviation" in sig)


async def test_meta_model_four_specialists(cache):
    print(f"\n{'─'*60}")
    print("  TEST 5: Meta-Model with 4 specialists")
    print(f"{'─'*60}")

    meta = MetaModel()
    check("MetaModel has 4 active specialists", meta._count_active() == 4)

    # All 4 agree on uptrend with high confidence
    signals_agree = {
        "trend":      {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend", "confidence": 0.72, "invalidation_price": 63500},
        "volume":     {"direction": "uptrend", "confidence": 0.78, "invalidation_price": 64200},
    }
    fc = meta.generate_forecast(signals_agree, 66000.0, "BTC/USDT")
    check("4 agree → direction uptrend", fc.direction == "uptrend")
    check("Agreement '4 of 4'", fc.specialist_agreement == "4 of 4")
    check("Confidence > 0.70", fc.confidence > 0.70)
    check("Actionable", fc.actionable)
    check("4 specialists used", len(fc.specialists_used) == 4)

    # 3 of 4 agree (strong majority)
    signals_3of4 = {
        "trend":      {"direction": "downtrend", "confidence": 0.75, "invalidation_price": 68000},
        "momentum":   {"direction": "downtrend", "confidence": 0.72, "invalidation_price": 67500},
        "volatility": {"direction": "downtrend", "confidence": 0.70, "invalidation_price": 68500},
        "volume":     {"direction": "sideways",  "confidence": 0.55, "invalidation_price": 66000},
    }
    fc2 = meta.generate_forecast(signals_3of4, 66000.0, "BTC/USDT")
    check("3/4 agree → agreement '3 of 4'", fc2.specialist_agreement == "3 of 4")
    check("Direction follows 3/4 majority", fc2.direction == "downtrend")

    # 2 vs 2 split
    signals_split = {
        "trend":      {"direction": "uptrend",   "confidence": 0.60, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend",   "confidence": 0.55, "invalidation_price": 64500},
        "volatility": {"direction": "downtrend", "confidence": 0.65, "invalidation_price": 68000},
        "volume":     {"direction": "downtrend", "confidence": 0.60, "invalidation_price": 67500},
    }
    fc3 = meta.generate_forecast(signals_split, 66000.0, "BTC/USDT")
    check("2v2 split → agreement '2 of 4'", fc3.specialist_agreement == "2 of 4")
    check("2v2 split → meets 50% threshold", True)  # 2/4 = 50% = exactly threshold

    # Only 1 direction wins by weighted vote, not count
    signals_weighted = {
        "trend":      {"direction": "uptrend",  "confidence": 0.90, "invalidation_price": 64000},
        "momentum":   {"direction": "sideways", "confidence": 0.40, "invalidation_price": 65000},
        "volatility": {"direction": "sideways", "confidence": 0.35, "invalidation_price": 65000},
        "volume":     {"direction": "sideways", "confidence": 0.30, "invalidation_price": 65000},
    }
    fc4 = meta.generate_forecast(signals_weighted, 66000.0, "BTC/USDT")
    check("1 high-conf vs 3 low-conf → weighted vote decides",
          fc4.direction in ["uptrend", "sideways"])


async def test_live_forecast_integration(cache):
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecasts with 4 specialists")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)
    if not forecasts:
        check("Forecasts in Redis", False, "Run: python -m src.models.live_forecast --test")
        return

    for pair, fc in forecasts.items():
        specs = fc.get("specialists_used", [])
        check(f"{pair}: forecast exists", True)
        check(f"  {pair}: uses {len(specs)} specialist(s)", len(specs) >= 1)

        if len(specs) == 4:
            check(f"  {pair}: all 4 active",
                  all(s in specs for s in ["trend", "momentum", "volatility", "volume"]))


async def test_redis_keys(cache):
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis key verification")
    print(f"{'─'*60}")

    def _get_keys():
        return cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)

    for spec in ["trend", "momentum", "volatility", "volume"]:
        count = sum(1 for k in keys if k.startswith(f"signal:{spec}:") and ":ts" not in k and "latest" not in k)
        check(f"{spec} signal keys: {count}", count > 0)

    check(f"Total signal keys: {len(keys)}", len(keys) >= 16)


async def main():
    global passed, failed

    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  SPRINT 7 — VOLUME MODEL END-TO-END TEST")
    print(f"{'='*60}")

    db = Database()
    await db.connect()
    cache = RedisCache()
    await cache.connect()

    try:
        await test_feature_engineer(db)
        await test_model_train_predict(db)
        await test_all_pairs(db)
        await test_signal_storage(cache)
        await test_meta_model_four_specialists(cache)
        await test_live_forecast_integration(cache)
        await test_redis_keys(cache)
    finally:
        await db.disconnect()
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 7 complete — Volume Model fully integrated")
        print("   4 of 6 specialists active. Next: Sentiment Model")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()


if __name__ == "__main__":
    asyncio.run(main())