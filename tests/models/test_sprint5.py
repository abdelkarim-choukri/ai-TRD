"""
test_sprint5.py — Tests
Sprint 5 end-to-end validation for Momentum Model.

Tests:
  1. MomentumFeatureEngineer — computes 30 features from OHLCV
  2. MomentumModel unit test — train, predict, save, load
  3. Signal generation — momentum signals stored in Redis
  4. Meta-Model integration — both trend + momentum signals consumed
  5. Forecast with 2 specialists — agreement and confidence
  6. Redis key verification — all signal keys present

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_sprint5
"""

import logging
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.momentum_features import MomentumFeatureEngineer
from src.models.momentum_model import MomentumModel, MomentumSignal, create_labels
from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals, get_all_momentum_signals, TRADING_PAIRS,
)
from src.models.live_forecast import get_all_forecasts
from src.data.database import Database
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}" + (f" — {detail}" if detail else ""))


async def test_feature_engineer(db: Database) -> None:
    """Test 1: MomentumFeatureEngineer computes all 30 features."""
    print(f"\n{'─'*60}")
    print("  TEST 1: Momentum feature engineering")
    print(f"{'─'*60}")

    fe = MomentumFeatureEngineer()
    feature_names = fe.get_feature_names()
    check("Feature names list has 30 items", len(feature_names) == 30)

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=500)
    check("OHLCV data fetched", df is not None and len(df) > 200)

    df_feat = fe.compute_all(df, dropna=True)
    check("Features computed without error", len(df_feat) > 0)

    # Check all features exist
    missing = [f for f in feature_names if f not in df_feat.columns]
    check(f"All 30 features present in output", len(missing) == 0,
          f"Missing: {missing}" if missing else "")

    # Check no NaN in features
    nan_count = df_feat[feature_names].isna().sum().sum()
    check("No NaN values in features", nan_count == 0,
          f"{nan_count} NaN values found")

    # Check feature ranges are reasonable
    check("RSI(14) in [0, 100]",
          df_feat["rsi_14"].between(0, 100).all())
    check("Stoch %K in [0, 100]",
          df_feat["stoch_k"].between(0, 100).all())
    check("Oscillator consensus in [-1, 1]",
          df_feat["oscillator_consensus"].between(-1.01, 1.01).all())


async def test_model_train_predict(db: Database) -> None:
    """Test 2: MomentumModel train and predict cycle."""
    print(f"\n{'─'*60}")
    print("  TEST 2: MomentumModel train + predict")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)

    # Test labels
    fe      = MomentumFeatureEngineer()
    df_feat = fe.compute_all(df, dropna=True)
    labels  = create_labels(df_feat)
    check("Labels created", len(labels) > 0)
    check("Labels have 3 classes", labels.nunique() == 3)

    # Train model (no tuning for speed)
    model = MomentumModel()
    metrics = model.train(df)

    check("Model trained", model.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("Fold scores recorded", len(metrics["fold_scores"]) == 5)

    # Predict
    signal = model.predict(df)
    check("Prediction returns MomentumSignal", isinstance(signal, MomentumSignal))
    check("Direction is valid",
          signal.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0, 1]", 0 <= signal.confidence <= 1)
    check("RSI value present", signal.rsi > 0)
    check("Stochastic K present", signal.stochastic_k >= 0)
    check("CCI present", isinstance(signal.cci, float))
    check("Momentum strength in [-1, 1]",
          -1.01 <= signal.momentum_strength <= 1.01)
    check("Invalidation price > 0", signal.invalidation_price > 0)

    # Feature importance
    imp = model.get_feature_importance()
    check("Feature importance has 30 rows", len(imp) == 30)
    check("Top feature has positive importance", imp.iloc[0]["importance"] > 0)

    # Save and load
    path = model.save("BTC/USDT")
    check("Model saved to disk", "momentum_model" in path)

    model2 = MomentumModel()
    model2.load("BTC/USDT")
    check("Model loaded from disk", model2.model is not None)

    signal2 = model2.predict(df)
    check("Loaded model predicts same direction",
          signal2.direction == signal.direction)


async def test_all_pairs(db: Database) -> None:
    """Test 3: Momentum model works for all 4 pairs."""
    print(f"\n{'─'*60}")
    print("  TEST 3: All pairs — train + predict")
    print(f"{'─'*60}")

    for pair in TRADING_PAIRS:
        df    = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = MomentumModel()

        try:
            model.train(df)
            signal = model.predict(df)
            signal.symbol = pair
            check(
                f"{pair}: {signal.direction} conf={signal.confidence:.3f}",
                signal.confidence > 0
            )
        except Exception as e:
            check(f"{pair}: train+predict", False, str(e))


async def test_signal_storage(cache: RedisCache) -> None:
    """Test 4: Momentum signals stored in Redis."""
    print(f"\n{'─'*60}")
    print("  TEST 4: Signal storage in Redis")
    print(f"{'─'*60}")

    # Check trend signals (should already exist)
    trend_signals = await get_all_trend_signals(cache)
    check(f"Trend signals in Redis: {len(trend_signals)}/4",
          len(trend_signals) > 0)

    # Check momentum signals
    momentum_signals = await get_all_momentum_signals(cache)
    check(f"Momentum signals in Redis: {len(momentum_signals)}/4",
          len(momentum_signals) > 0)

    for pair in TRADING_PAIRS:
        if pair in momentum_signals:
            sig = momentum_signals[pair]
            check(f"  {pair} has direction", "direction" in sig)
            check(f"  {pair} has confidence", "confidence" in sig)
            check(f"  {pair} has model_type=momentum",
                  sig.get("model_type") == "momentum")
            check(f"  {pair} has rsi", "rsi" in sig)


async def test_meta_model_two_specialists(cache: RedisCache) -> None:
    """Test 5: Meta-Model with 2 specialists."""
    print(f"\n{'─'*60}")
    print("  TEST 5: Meta-Model with trend + momentum")
    print(f"{'─'*60}")

    meta = MetaModel()
    check("MetaModel has 2 active specialists", meta._count_active() == 2)

    # Synthetic test: both agree on uptrend
    signals_agree = {
        "trend":    {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum": {"direction": "uptrend", "confidence": 0.80, "rsi": 65, "invalidation_price": 64500},
    }
    fc = meta.generate_forecast(signals_agree, 66000.0, "BTC/USDT")
    check("Both agree uptrend → direction is uptrend", fc.direction == "uptrend")
    check("Agreement is '2 of 2'", fc.specialist_agreement == "2 of 2")
    check("Confidence > 0.70 (both high)", fc.confidence > 0.70)
    check("Actionable when both agree with high conf", fc.actionable)
    check("Forecast price > current (uptrend)", fc.forecast_price > 66000.0)
    check("2 specialists used", len(fc.specialists_used) == 2)

    # Synthetic: disagree
    signals_disagree = {
        "trend":    {"direction": "uptrend",   "confidence": 0.60, "invalidation_price": 64000},
        "momentum": {"direction": "downtrend", "confidence": 0.65, "invalidation_price": 68000},
    }
    fc2 = meta.generate_forecast(signals_disagree, 66000.0, "BTC/USDT")
    check("Disagreement → agreement is '1 of 2'", fc2.specialist_agreement == "1 of 2")
    check("Disagreement → not actionable", not fc2.actionable)

    # Synthetic: both sideways, low confidence
    signals_side = {
        "trend":    {"direction": "sideways", "confidence": 0.50, "invalidation_price": 65000},
        "momentum": {"direction": "sideways", "confidence": 0.55, "invalidation_price": 65000},
    }
    fc3 = meta.generate_forecast(signals_side, 66000.0, "BTC/USDT")
    check("Both sideways → not actionable", not fc3.actionable)
    check("Both sideways → direction is sideways", fc3.direction == "sideways")

    # Only trend signal (momentum missing)
    signals_one = {
        "trend": {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64000},
    }
    fc4 = meta.generate_forecast(signals_one, 66000.0, "BTC/USDT")
    check("Only 1 specialist → agreement '1 of 1'", fc4.specialist_agreement == "1 of 1")
    check("Only 1 specialist → still works", fc4.direction == "uptrend")


async def test_live_forecast_integration(cache: RedisCache) -> None:
    """Test 6: Live forecasts now use 2 specialists."""
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecast integration")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)

    if not forecasts:
        check("Forecasts in Redis", False,
              "Run: python -m src.models.live_forecast --test")
        return

    for pair, fc in forecasts.items():
        specs = fc.get("specialists_used", [])
        check(f"{pair}: forecast exists", True)
        check(f"  {pair}: uses {len(specs)} specialist(s)", len(specs) >= 1)
        check(f"  {pair}: has agreement field",
              "specialist_agreement" in fc)

        if len(specs) == 2:
            check(f"  {pair}: both trend+momentum active",
                  "trend" in specs and "momentum" in specs)


async def test_redis_keys(cache: RedisCache) -> None:
    """Test 7: All expected Redis keys present."""
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis key verification")
    print(f"{'─'*60}")

    def _get_keys():
        return cache.client.keys("signal:*")

    keys = await asyncio.to_thread(_get_keys)

    trend_keys    = [k for k in keys if k.startswith("signal:trend:") and ":ts" not in k and "latest" not in k]
    momentum_keys = [k for k in keys if k.startswith("signal:momentum:") and ":ts" not in k and "latest" not in k]

    check(f"Trend signal keys: {len(trend_keys)}", len(trend_keys) > 0)
    check(f"Momentum signal keys: {len(momentum_keys)}", len(momentum_keys) > 0)
    check(f"Total signal keys (incl timestamps): {len(keys)}", len(keys) >= 8)


async def main() -> None:
    global passed, failed

    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  SPRINT 5 — MOMENTUM MODEL END-TO-END TEST")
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
        await test_meta_model_two_specialists(cache)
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
        print("\n✅ Sprint 5 complete — Momentum Model fully integrated")
        print("   2 of 6 specialists active. Next: Volatility Model")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")

    print()


if __name__ == "__main__":
    asyncio.run(main())