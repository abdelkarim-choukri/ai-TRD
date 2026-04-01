"""
test_meta_stacker.py — Tests
Meta-Model v2 (LightGBM Stacker) validation.

Tests:
  1. MetaStacker — training data generation
  2. MetaStacker — train, predict, save, load
  3. All pairs — train + predict
  4. MetaModel auto-detection — v2 when stacker exists
  5. MetaModel fallback — v1 when stacker missing
  6. Live forecast — v2 integration
  7. Feature importance — meta-features ranked
  8. V2 vs V1 comparison

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_meta_stacker
"""

import logging
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.meta_stacker import MetaStacker, META_FEATURE_NAMES, SPECIALIST_ORDER
from src.models.meta_model import MetaModel, Forecast
from src.models.live_forecast import get_all_forecasts
from src.data.database import Database
from src.data.cache import RedisCache

TRADING_PAIRS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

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

async def test_training_data_gen(db):
    print(f"\n{'─'*60}")
    print("  TEST 1: Training data generation")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)
    stacker = MetaStacker()
    meta_df, common_idx = stacker._generate_specialist_predictions(df, "BTC/USDT")

    check("Meta-features generated", len(meta_df) > 0)
    check(f"Has {len(META_FEATURE_NAMES)} columns", len(meta_df.columns) == len(META_FEATURE_NAMES))
    check("No NaN in meta-features", meta_df.isna().sum().sum() == 0)
    check("Common index has >500 rows", len(common_idx) > 500)

    # Check feature ranges
    for spec in SPECIALIST_ORDER:
        d_col = f"{spec}_direction"
        c_col = f"{spec}_confidence"
        check(f"{spec} direction in [-1,0,1]", meta_df[d_col].isin([-1.0, 0.0, 1.0]).all())
        check(f"{spec} confidence in [0,1]", meta_df[c_col].between(0, 1.001).all())

    check("Agreement count in [1,6]", meta_df["agreement_count"].between(1, 6).all())
    check("Avg confidence in [0,1]", meta_df["avg_confidence"].between(0, 1.001).all())

async def test_train_predict(db):
    print(f"\n{'─'*60}")
    print("  TEST 2: MetaStacker train + predict")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)
    stacker = MetaStacker()
    metrics = stacker.train(df, "BTC/USDT")

    check("Stacker trained", stacker.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("5 fold scores", len(metrics["fold_scores"]) == 5)

    # Predict from mock signals
    signals = {
        "trend":      {"direction": "uptrend", "confidence": 0.75},
        "momentum":   {"direction": "uptrend", "confidence": 0.80},
        "volatility": {"direction": "uptrend", "confidence": 0.72},
        "volume":     {"direction": "uptrend", "confidence": 0.78},
        "sentiment":  {"direction": "uptrend", "confidence": 0.76},
        "onchain":    {"direction": "uptrend", "confidence": 0.74},
    }
    direction, confidence = stacker.predict_from_signals(signals)
    check("Returns direction string", direction in ["uptrend", "downtrend", "sideways"])
    check("Returns confidence in [0,1]", 0 <= confidence <= 1)

    # Save + load
    path = stacker.save("BTC/USDT")
    check("Saved", "meta_stacker" in path)

    stacker2 = MetaStacker()
    stacker2.load("BTC/USDT")
    check("Loaded", stacker2.model is not None)

    d2, c2 = stacker2.predict_from_signals(signals)
    check("Loaded model same direction", d2 == direction)

async def test_all_pairs(db):
    print(f"\n{'─'*60}")
    print("  TEST 3: All pairs — train + predict")
    print(f"{'─'*60}")

    for pair in TRADING_PAIRS:
        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        stacker = MetaStacker()
        try:
            metrics = stacker.train(df, pair)
            stacker.save(pair)
            signals = {
                "trend":      {"direction": "sideways", "confidence": 0.55},
                "momentum":   {"direction": "sideways", "confidence": 0.60},
                "volatility": {"direction": "sideways", "confidence": 0.65},
                "volume":     {"direction": "sideways", "confidence": 0.55},
                "sentiment":  {"direction": "sideways", "confidence": 0.58},
                "onchain":    {"direction": "sideways", "confidence": 0.62},
            }
            d, c = stacker.predict_from_signals(signals)
            check(f"{pair}: CV={metrics['cv_accuracy']:.3f} gap={metrics['overfit_gap']:.3f} → {d} {c:.3f}",
                  metrics["cv_accuracy"] > 0.30)
        except Exception as e:
            check(f"{pair}: train+predict", False, str(e))

async def test_auto_detection(cache):
    print(f"\n{'─'*60}")
    print("  TEST 4: MetaModel auto-detection (v2)")
    print(f"{'─'*60}")

    meta = MetaModel()
    check(f"Version: {meta.version}", meta.version == "v2_stacker")
    check("Stackers loaded", len(meta.stackers) > 0)
    check(f"Stackers for {len(meta.stackers)} pairs", len(meta.stackers) == 4)

    # Test v2 forecast
    signals = {
        "trend":      {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend", "confidence": 0.72, "invalidation_price": 63500},
        "volume":     {"direction": "uptrend", "confidence": 0.78, "invalidation_price": 64200},
        "sentiment":  {"direction": "uptrend", "confidence": 0.76, "invalidation_price": 64100},
        "onchain":    {"direction": "uptrend", "confidence": 0.74, "invalidation_price": 63800},
    }
    fc = meta.generate_forecast(signals, 66000.0, "BTC/USDT")
    check("Forecast generated", fc is not None)
    check("Uses v2_stacker", fc.meta_model_version == "v2_stacker")
    check("Direction valid", fc.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0,1]", 0 <= fc.confidence <= 1)
    check("6 specialists used", len(fc.specialists_used) == 6)
    check("Has agreement string", " of " in fc.specialist_agreement)

async def test_v1_fallback(cache):
    print(f"\n{'─'*60}")
    print("  TEST 5: V1 fallback behavior")
    print(f"{'─'*60}")

    meta = MetaModel()

    # Test with unknown pair (no stacker) → should fallback
    signals = {
        "trend":      {"direction": "downtrend", "confidence": 0.75, "invalidation_price": 3000},
        "momentum":   {"direction": "downtrend", "confidence": 0.72, "invalidation_price": 2900},
        "volatility": {"direction": "sideways",  "confidence": 0.60, "invalidation_price": 2800},
        "volume":     {"direction": "downtrend", "confidence": 0.68, "invalidation_price": 3100},
        "sentiment":  {"direction": "sideways",  "confidence": 0.55, "invalidation_price": 2850},
        "onchain":    {"direction": "downtrend", "confidence": 0.65, "invalidation_price": 3050},
    }
    fc = meta.generate_forecast(signals, 2500.0, "UNKNOWN/PAIR")
    check("Unknown pair → v1 fallback", fc.meta_model_version == "v1_weighted_avg")
    check("Still produces valid forecast", fc.direction in ["uptrend", "downtrend", "sideways"])

async def test_live_forecast(cache):
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecast with v2")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)
    if not forecasts:
        check("Forecasts in Redis", False, "Run: python -m src.models.live_forecast --test")
        return

    for pair, fc in forecasts.items():
        check(f"{pair}: forecast exists", True)
        version = fc.get("meta_model_version", "unknown")
        check(f"  {pair}: version={version}", version in ["v2_stacker", "v1_weighted_avg"])
        specs = fc.get("specialists_used", [])
        check(f"  {pair}: {len(specs)} specialists", len(specs) >= 1)

async def test_feature_importance():
    print(f"\n{'─'*60}")
    print("  TEST 7: Meta-feature importance")
    print(f"{'─'*60}")

    stacker = MetaStacker()
    try:
        stacker.load("BTC/USDT")
    except FileNotFoundError:
        check("BTC stacker exists", False)
        return

    imp = stacker.get_feature_importance()
    check(f"Has {len(META_FEATURE_NAMES)} features", len(imp) == len(META_FEATURE_NAMES))
    check("Top feature has positive importance", imp.iloc[0]["importance"] > 0)

    print(f"\n  Top meta-features (BTC/USDT):")
    for _, r in imp.head(5).iterrows():
        print(f"    {r['feature']:25s} {r['importance']:.0f}")

async def test_v2_vs_v1():
    print(f"\n{'─'*60}")
    print("  TEST 8: V2 vs V1 comparison")
    print(f"{'─'*60}")

    meta = MetaModel()

    # Same signals, compare v1 vs v2 output
    signals = {
        "trend":      {"direction": "uptrend",   "confidence": 0.70, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend",   "confidence": 0.65, "invalidation_price": 64500},
        "volatility": {"direction": "sideways",  "confidence": 0.60, "invalidation_price": 65000},
        "volume":     {"direction": "uptrend",   "confidence": 0.55, "invalidation_price": 64200},
        "sentiment":  {"direction": "downtrend", "confidence": 0.45, "invalidation_price": 68000},
        "onchain":    {"direction": "uptrend",   "confidence": 0.58, "invalidation_price": 63800},
    }

    # V2 (stacker)
    fc_v2 = meta._forecast_v2(signals, 66000.0, "BTC/USDT")
    # V1 (weighted avg)
    fc_v1 = meta._forecast_v1(signals, 66000.0, "BTC/USDT")

    print(f"\n  V1 (weighted avg): {fc_v1.direction} conf={fc_v1.confidence:.4f}")
    print(f"  V2 (stacker):     {fc_v2.direction} conf={fc_v2.confidence:.4f}")

    check("V1 produces valid forecast", fc_v1.direction in ["uptrend", "downtrend", "sideways"])
    check("V2 produces valid forecast", fc_v2.direction in ["uptrend", "downtrend", "sideways"])
    check("Both have agreement strings", " of " in fc_v1.specialist_agreement and " of " in fc_v2.specialist_agreement)
    check("V1 version tag correct", fc_v1.meta_model_version == "v1_weighted_avg")
    check("V2 version tag correct", fc_v2.meta_model_version == "v2_stacker")

async def main():
    global passed, failed
    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  META-MODEL v2 — LIGHTGBM STACKER UPGRADE TEST")
    print(f"{'='*60}")

    db = Database()
    await db.connect()
    cache = RedisCache()
    await cache.connect()

    try:
        await test_training_data_gen(db)
        await test_train_predict(db)
        await test_all_pairs(db)
        await test_auto_detection(cache)
        await test_v1_fallback(cache)
        await test_live_forecast(cache)
        await test_feature_importance()
        await test_v2_vs_v1()
    finally:
        await db.disconnect()
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Meta-Model v2 (LightGBM Stacker) fully operational")
        print("   Phase 2 COMPLETE — all items delivered")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()

if __name__ == "__main__":
    asyncio.run(main())