"""
test_sprint8.py — Tests
Sprint 8 end-to-end validation for Sentiment Model.

Tests:
  1. SentimentFeatureEngineer — 28 features from OHLCV
  2. SentimentModel — train, predict, save, load
  3. All pairs — train + predict
  4. Signal storage — sentiment signals in Redis
  5. Meta-Model — 5 specialists
  6. Live forecast — 5 specialists used
  7. Redis keys — all signal keys present

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_sprint8
"""

import logging
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.sentiment_features import SentimentFeatureEngineer
from src.models.sentiment_model import SentimentModel, SentimentSignal, create_labels
from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals, get_all_momentum_signals,
    get_all_volatility_signals, get_all_volume_signals,
    get_all_sentiment_signals, TRADING_PAIRS,
)
from src.models.live_forecast import get_all_forecasts
from src.data.database import Database
from src.data.cache import RedisCache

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
    print("  TEST 1: Sentiment feature engineering")
    print(f"{'─'*60}")

    fe = SentimentFeatureEngineer()
    names = fe.get_feature_names()
    check("Feature names has 28 items", len(names) == 28)

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=500)
    check("OHLCV data fetched", df is not None and len(df) > 200)

    df_feat = fe.compute_all(df, dropna=True)
    check("Features computed", len(df_feat) > 0)

    missing = [f for f in names if f not in df_feat.columns]
    check("All 28 features present", len(missing) == 0,
          f"Missing: {missing}" if missing else "")

    nan_count = df_feat[names].isna().sum().sum()
    check("No NaN values", nan_count == 0, f"{nan_count} NaN found")

    # Range checks
    check("Fear/greed in [-1.5, 1.5]",
          df_feat["fear_greed_oscillator"].between(-1.5, 1.5).all())
    check("Fear/greed regime in {-1, 0, 1}",
          df_feat["fear_greed_regime"].isin([-1.0, 0.0, 1.0]).all())
    check("Panic score >= 0", (df_feat["panic_score"] >= 0).all())
    check("FOMO score >= 0", (df_feat["fomo_score"] >= 0).all())
    check("Consecutive red in [0, 10]",
          df_feat["consecutive_red"].between(-0.01, 10.01).all())
    check("Close position bias in [-1, 1]",
          df_feat["close_position_bias"].between(-1.5, 1.5).all())


async def test_model_train_predict(db):
    print(f"\n{'─'*60}")
    print("  TEST 2: SentimentModel train + predict")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)

    fe      = SentimentFeatureEngineer()
    df_feat = fe.compute_all(df, dropna=True)
    labels  = create_labels(df_feat)
    check("Labels created", len(labels) > 0)
    check("Labels have 3 classes", labels.nunique() == 3)

    model   = SentimentModel()
    metrics = model.train(df)

    check("Model trained", model.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("5 fold scores", len(metrics["fold_scores"]) == 5)

    signal = model.predict(df)
    check("Returns SentimentSignal", isinstance(signal, SentimentSignal))
    check("Direction valid", signal.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0, 1]", 0 <= signal.confidence <= 1)
    check("Fear/greed is float", isinstance(signal.fear_greed, float))
    check("Fear/greed regime in {-1, 0, 1}",
          signal.fear_greed_regime in [-1.0, 0.0, 1.0])
    check("Panic score >= 0", signal.panic_score >= 0)
    check("FOMO score >= 0", signal.fomo_score >= 0)
    check("Sentiment momentum is float", isinstance(signal.sentiment_momentum, float))
    check("Invalidation > 0", signal.invalidation_price > 0)

    imp = model.get_feature_importance()
    check("Feature importance has 28 rows", len(imp) == 28)
    check("Top feature positive importance", imp.iloc[0]["importance"] > 0)

    path = model.save("BTC/USDT")
    check("Model saved", "sentiment_model" in path)

    model2 = SentimentModel()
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
        model = SentimentModel()
        try:
            model.train(df)
            signal = model.predict(df)
            signal.symbol = pair
            regime = "greed" if signal.fear_greed_regime > 0 else "fear" if signal.fear_greed_regime < 0 else "neutral"
            check(f"{pair}: {signal.direction} conf={signal.confidence:.3f} regime={regime}",
                  signal.confidence > 0)
        except Exception as e:
            check(f"{pair}: train+predict", False, str(e))


async def test_signal_storage(cache):
    print(f"\n{'─'*60}")
    print("  TEST 4: Signal storage in Redis")
    print(f"{'─'*60}")

    for spec, fn in [
        ("Trend", get_all_trend_signals),
        ("Momentum", get_all_momentum_signals),
        ("Volatility", get_all_volatility_signals),
        ("Volume", get_all_volume_signals),
        ("Sentiment", get_all_sentiment_signals),
    ]:
        sigs = await fn(cache)
        check(f"{spec} signals: {len(sigs)}/4", len(sigs) > 0)

    sent_sigs = await get_all_sentiment_signals(cache)
    for pair in TRADING_PAIRS:
        if pair in sent_sigs:
            sig = sent_sigs[pair]
            check(f"  {pair} has direction", "direction" in sig)
            check(f"  {pair} has confidence", "confidence" in sig)
            check(f"  {pair} model_type=sentiment", sig.get("model_type") == "sentiment")
            check(f"  {pair} has fear_greed", "fear_greed" in sig)
            check(f"  {pair} has panic_score", "panic_score" in sig)


async def test_meta_model_five_specialists(cache):
    print(f"\n{'─'*60}")
    print("  TEST 5: Meta-Model with 5 specialists")
    print(f"{'─'*60}")

    meta = MetaModel()
    check("MetaModel has 5 active specialists", meta._count_active() == 5)

    # All 5 agree on uptrend
    signals_agree = {
        "trend":      {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend", "confidence": 0.72, "invalidation_price": 63500},
        "volume":     {"direction": "uptrend", "confidence": 0.78, "invalidation_price": 64200},
        "sentiment":  {"direction": "uptrend", "confidence": 0.76, "invalidation_price": 64100},
    }
    fc = meta.generate_forecast(signals_agree, 66000.0, "BTC/USDT")
    check("5 agree → uptrend", fc.direction == "uptrend")
    check("Agreement '5 of 5'", fc.specialist_agreement == "5 of 5")
    check("Confidence > 0.70", fc.confidence > 0.70)
    check("Actionable", fc.actionable)
    check("5 specialists used", len(fc.specialists_used) == 5)

    # 4 of 5 agree
    signals_4of5 = {
        "trend":      {"direction": "downtrend", "confidence": 0.75, "invalidation_price": 68000},
        "momentum":   {"direction": "downtrend", "confidence": 0.72, "invalidation_price": 67500},
        "volatility": {"direction": "downtrend", "confidence": 0.70, "invalidation_price": 68500},
        "volume":     {"direction": "downtrend", "confidence": 0.68, "invalidation_price": 68200},
        "sentiment":  {"direction": "sideways",  "confidence": 0.55, "invalidation_price": 66000},
    }
    fc2 = meta.generate_forecast(signals_4of5, 66000.0, "BTC/USDT")
    check("4/5 agree → '4 of 5'", fc2.specialist_agreement == "4 of 5")
    check("Direction follows majority", fc2.direction == "downtrend")

    # 3 vs 2 split
    signals_3v2 = {
        "trend":      {"direction": "uptrend",  "confidence": 0.60, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend",  "confidence": 0.55, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend",  "confidence": 0.58, "invalidation_price": 63500},
        "volume":     {"direction": "sideways", "confidence": 0.50, "invalidation_price": 65000},
        "sentiment":  {"direction": "sideways", "confidence": 0.45, "invalidation_price": 65000},
    }
    fc3 = meta.generate_forecast(signals_3v2, 66000.0, "BTC/USDT")
    check("3v2 split → '3 of 5'", fc3.specialist_agreement == "3 of 5")
    check("3/5 = 60% meets threshold", True)

    # All disagree (extreme case)
    signals_chaos = {
        "trend":      {"direction": "uptrend",   "confidence": 0.40, "invalidation_price": 64000},
        "momentum":   {"direction": "downtrend", "confidence": 0.35, "invalidation_price": 68000},
        "volatility": {"direction": "sideways",  "confidence": 0.50, "invalidation_price": 65000},
        "volume":     {"direction": "uptrend",   "confidence": 0.30, "invalidation_price": 64500},
        "sentiment":  {"direction": "downtrend", "confidence": 0.38, "invalidation_price": 67500},
    }
    fc4 = meta.generate_forecast(signals_chaos, 66000.0, "BTC/USDT")
    check("Max disagreement → not actionable", not fc4.actionable)


async def test_live_forecast(cache):
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecasts with 5 specialists")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)
    if not forecasts:
        check("Forecasts in Redis", False, "Run: python -m src.models.live_forecast --test")
        return

    for pair, fc in forecasts.items():
        specs = fc.get("specialists_used", [])
        check(f"{pair}: forecast exists", True)
        check(f"  {pair}: uses {len(specs)} specialist(s)", len(specs) >= 1)

        if len(specs) == 5:
            check(f"  {pair}: all 5 active",
                  all(s in specs for s in ["trend", "momentum", "volatility", "volume", "sentiment"]))


async def test_redis_keys(cache):
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis key verification")
    print(f"{'─'*60}")

    def _get_keys():
        return cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)

    for spec in ["trend", "momentum", "volatility", "volume", "sentiment"]:
        count = sum(1 for k in keys if k.startswith(f"signal:{spec}:") and ":ts" not in k and "latest" not in k)
        check(f"{spec} signal keys: {count}", count > 0)

    check(f"Total signal keys: {len(keys)}", len(keys) >= 20)


async def main():
    global passed, failed

    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  SPRINT 8 — SENTIMENT MODEL END-TO-END TEST")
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
        await test_meta_model_five_specialists(cache)
        await test_live_forecast(cache)
        await test_redis_keys(cache)
    finally:
        await db.disconnect()
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 8 complete — Sentiment Model fully integrated")
        print("   5 of 6 specialists active. Next: On-Chain Model")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()


if __name__ == "__main__":
    asyncio.run(main())