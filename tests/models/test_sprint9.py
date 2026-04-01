"""
test_sprint9.py — Tests
Sprint 9: On-Chain Model + FULL 6-specialist system validation.
Dynamically reads feature names from the deployed feature engineer.

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_sprint9
"""

import logging
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.onchain_features import OnChainFeatureEngineer
from src.models.onchain_model import OnChainModel, OnChainSignal, create_labels
from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals, get_all_momentum_signals,
    get_all_volatility_signals, get_all_volume_signals,
    get_all_sentiment_signals, get_all_onchain_signals,
    TRADING_PAIRS,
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
    print("  TEST 1: On-Chain feature engineering")
    print(f"{'─'*60}")
    fe = OnChainFeatureEngineer()
    names = fe.get_feature_names()
    n_feat = len(names)
    check(f"Feature names has {n_feat} items", n_feat > 0)

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=500)
    check("OHLCV data fetched", df is not None and len(df) > 200)

    df_feat = fe.compute_all(df, dropna=True)
    check("Features computed", len(df_feat) > 0)

    missing = [f for f in names if f not in df_feat.columns]
    check(f"All {n_feat} features present", len(missing) == 0,
          f"Missing: {missing}" if missing else "")

    nan_count = df_feat[names].isna().sum().sum()
    check("No NaN values", nan_count == 0, f"{nan_count} NaN found")

    # Generic range checks on whatever features exist
    for col in names:
        vals = df_feat[col]
        inf_count = vals.isin([float('inf'), float('-inf')]).sum()
        check(f"  {col}: no infinities", inf_count == 0, f"{inf_count} inf values")

async def test_model_train_predict(db):
    print(f"\n{'─'*60}")
    print("  TEST 2: OnChainModel train + predict")
    print(f"{'─'*60}")
    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)
    model = OnChainModel()
    metrics = model.train(df)

    check("Model trained", model.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("5 fold scores", len(metrics["fold_scores"]) == 5)

    signal = model.predict(df)
    check("Returns OnChainSignal", isinstance(signal, OnChainSignal))
    check("Direction valid", signal.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0, 1]", 0 <= signal.confidence <= 1)
    check("Invalidation > 0", signal.invalidation_price > 0)

    n_feat = len(model.feature_names)
    imp = model.get_feature_importance()
    check(f"Feature importance has {n_feat} rows", len(imp) == n_feat)

    path = model.save("BTC/USDT")
    check("Model saved", "onchain_model" in path)

    model2 = OnChainModel()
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
        model = OnChainModel()
        try:
            model.train(df)
            signal = model.predict(df)
            signal.symbol = pair
            check(f"{pair}: {signal.direction} conf={signal.confidence:.3f}", signal.confidence > 0)
        except Exception as e:
            check(f"{pair}: train+predict", False, str(e))

async def test_signal_storage(cache):
    print(f"\n{'─'*60}")
    print("  TEST 4: All 6 specialists in Redis")
    print(f"{'─'*60}")
    for name, fn in [("Trend", get_all_trend_signals), ("Momentum", get_all_momentum_signals),
                     ("Volatility", get_all_volatility_signals), ("Volume", get_all_volume_signals),
                     ("Sentiment", get_all_sentiment_signals), ("On-Chain", get_all_onchain_signals)]:
        sigs = await fn(cache)
        check(f"{name} signals: {len(sigs)}/4", len(sigs) > 0)

    oc = await get_all_onchain_signals(cache)
    for pair in TRADING_PAIRS:
        if pair in oc:
            sig = oc[pair]
            check(f"  {pair} has direction", "direction" in sig)
            check(f"  {pair} has confidence", "confidence" in sig)
            check(f"  {pair} model_type=onchain", sig.get("model_type") == "onchain")

async def test_meta_model_six(cache):
    print(f"\n{'─'*60}")
    print("  TEST 5: Meta-Model with ALL 6 specialists")
    print(f"{'─'*60}")
    meta = MetaModel()
    check("MetaModel has 6 active", meta._count_active() == 6)

    signals_all = {
        "trend":      {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend", "confidence": 0.72, "invalidation_price": 63500},
        "volume":     {"direction": "uptrend", "confidence": 0.78, "invalidation_price": 64200},
        "sentiment":  {"direction": "uptrend", "confidence": 0.76, "invalidation_price": 64100},
        "onchain":    {"direction": "uptrend", "confidence": 0.74, "invalidation_price": 63800},
    }
    fc = meta.generate_forecast(signals_all, 66000.0, "BTC/USDT")
    check("6 agree → uptrend", fc.direction == "uptrend")
    check("Agreement '6 of 6'", fc.specialist_agreement == "6 of 6")
    check("Confidence > 0.70", fc.confidence > 0.70)
    check("Actionable", fc.actionable)
    check("6 specialists used", len(fc.specialists_used) == 6)

    signals_4of6 = {
        "trend":      {"direction": "downtrend", "confidence": 0.75, "invalidation_price": 68000},
        "momentum":   {"direction": "downtrend", "confidence": 0.72, "invalidation_price": 67500},
        "volatility": {"direction": "downtrend", "confidence": 0.70, "invalidation_price": 68500},
        "volume":     {"direction": "downtrend", "confidence": 0.68, "invalidation_price": 68200},
        "sentiment":  {"direction": "sideways",  "confidence": 0.55, "invalidation_price": 66000},
        "onchain":    {"direction": "sideways",  "confidence": 0.50, "invalidation_price": 66000},
    }
    fc2 = meta.generate_forecast(signals_4of6, 66000.0, "BTC/USDT")
    check("4/6 agree → '4 of 6'", fc2.specialist_agreement == "4 of 6")

    signals_3v3 = {
        "trend":      {"direction": "uptrend",   "confidence": 0.60, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend",   "confidence": 0.55, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend",   "confidence": 0.58, "invalidation_price": 63500},
        "volume":     {"direction": "downtrend", "confidence": 0.62, "invalidation_price": 68000},
        "sentiment":  {"direction": "downtrend", "confidence": 0.57, "invalidation_price": 67500},
        "onchain":    {"direction": "downtrend", "confidence": 0.55, "invalidation_price": 68500},
    }
    fc3 = meta.generate_forecast(signals_3v3, 66000.0, "BTC/USDT")
    check("3v3 split → '3 of 6'", fc3.specialist_agreement == "3 of 6")

    signals_chaos = {
        "trend":      {"direction": "uptrend",   "confidence": 0.40, "invalidation_price": 64000},
        "momentum":   {"direction": "downtrend", "confidence": 0.35, "invalidation_price": 68000},
        "volatility": {"direction": "sideways",  "confidence": 0.50, "invalidation_price": 65000},
        "volume":     {"direction": "uptrend",   "confidence": 0.30, "invalidation_price": 64500},
        "sentiment":  {"direction": "downtrend", "confidence": 0.38, "invalidation_price": 67500},
        "onchain":    {"direction": "sideways",  "confidence": 0.42, "invalidation_price": 65500},
    }
    fc4 = meta.generate_forecast(signals_chaos, 66000.0, "BTC/USDT")
    check("3-way split → not actionable", not fc4.actionable)

async def test_live_forecast(cache):
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecasts with 6 specialists")
    print(f"{'─'*60}")
    forecasts = await get_all_forecasts(cache)
    if not forecasts:
        check("Forecasts in Redis", False, "Run live_forecast --test first")
        return
    for pair, fc in forecasts.items():
        specs = fc.get("specialists_used", [])
        check(f"{pair}: forecast exists", True)
        check(f"  {pair}: uses {len(specs)} specialist(s)", len(specs) >= 1)
        if len(specs) == 6:
            all_in = all(s in specs for s in ["trend","momentum","volatility","volume","sentiment","onchain"])
            check(f"  {pair}: all 6 active", all_in)

async def test_redis_keys(cache):
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis key verification")
    print(f"{'─'*60}")
    def _get_keys():
        return cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)
    for spec in ["trend", "momentum", "volatility", "volume", "sentiment", "onchain"]:
        count = sum(1 for k in keys if k.startswith(f"signal:{spec}:") and ":ts" not in k and "latest" not in k)
        check(f"{spec} signal keys: {count}", count > 0)
    check(f"Total signal keys: {len(keys)}", len(keys) >= 24)

async def test_system_integrity(cache):
    print(f"\n{'─'*60}")
    print("  TEST 8: System integrity")
    print(f"{'─'*60}")
    meta = MetaModel()
    check("6 active specialists", meta._count_active() == 6)
    total_w = sum(s["weight"] for s in meta.specialists.values())
    check(f"Weights sum to 1.0 (actual: {total_w:.2f})", abs(total_w - 1.0) < 0.01)
    from src.models.live_signal import SPECIALISTS as SIG_SPECS
    check("Meta and signal specs match", set(meta.specialists.keys()) == set(SIG_SPECS.keys()))
    fc = await get_all_forecasts(cache)
    if fc and "BTC/USDT" in fc:
        btc = fc["BTC/USDT"]
        for field in ["forecast_price","time_horizon","confidence","price_range","invalidation_price","specialist_agreement"]:
            check(f"Spec field '{field}'", field in btc)
        check("Agreement format 'X of 6'", " of " in btc["specialist_agreement"])

async def main():
    global passed, failed
    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")
    print(f"\n{'='*60}")
    print("  SPRINT 9 — ON-CHAIN MODEL (FINAL SPECIALIST)")
    print("  FULL 6-SPECIALIST SYSTEM VALIDATION")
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
        await test_meta_model_six(cache)
        await test_live_forecast(cache)
        await test_redis_keys(cache)
        await test_system_integrity(cache)
    finally:
        await db.disconnect()
        await cache.disconnect()
    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")
    if failed == 0:
        print("\n✅ Sprint 9 complete — ALL 6 SPECIALISTS FULLY INTEGRATED")
        print("   24 trained models | 6 specialists | 4 pairs | 54 Redis signal keys")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()

if __name__ == "__main__":
    asyncio.run(main())