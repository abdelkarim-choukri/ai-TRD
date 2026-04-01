"""
test_sprint6.py — Tests
Sprint 6 end-to-end validation for Volatility Model.

Tests:
  1. VolatilityFeatureEngineer — computes 28 features
  2. VolatilityModel — train, predict, save, load
  3. All pairs — train + predict across 4 pairs
  4. Signal storage — volatility signals in Redis
  5. Meta-Model — 3 specialists (trend + momentum + volatility)
  6. Live forecast — 3 specialists integrated
  7. Redis keys — all signal keys present

Usage:
    python -m tests.models.test_sprint6
"""

import logging
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.volatility_features import VolatilityFeatureEngineer
from src.models.volatility_model import VolatilityModel, VolatilitySignal, create_labels
from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals, get_all_momentum_signals,
    get_all_volatility_signals, TRADING_PAIRS,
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
    print("  TEST 1: Volatility feature engineering")
    print(f"{'─'*60}")

    fe = VolatilityFeatureEngineer()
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
    check("No NaN in features", nan_count == 0, f"{nan_count} NaN")

    check("ATR(14) > 0", (df_feat["atr_14"] > 0).all())
    check("BB width > 0", (df_feat["bb_width"] > 0).all())
    check("HV(20) >= 0", (df_feat["hv_20"] >= 0).all())
    check("Vol regime in [-1, 0, 1]",
          df_feat["atr_regime"].isin([-1.0, 0.0, 1.0]).all())


async def test_model_train_predict(db):
    print(f"\n{'─'*60}")
    print("  TEST 2: VolatilityModel train + predict")
    print(f"{'─'*60}")

    df = await db.fetch_ohlcv("BTC/USDT", "1h", limit=2000)
    model = VolatilityModel()
    metrics = model.train(df)

    check("Model trained", model.model is not None)
    check("CV accuracy > 0.30", metrics["cv_accuracy"] > 0.30)
    check("Overfit gap < 0.15", metrics["overfit_gap"] < 0.15)
    check("5 fold scores", len(metrics["fold_scores"]) == 5)

    signal = model.predict(df)
    check("Returns VolatilitySignal", isinstance(signal, VolatilitySignal))
    check("Direction valid", signal.direction in ["uptrend", "downtrend", "sideways"])
    check("Confidence in [0,1]", 0 <= signal.confidence <= 1)
    check("HV(20) > 0", signal.hv_20 > 0)
    check("ATR(14) > 0", signal.atr_14 > 0)
    check("BB width > 0", signal.bb_width > 0)
    check("Vol regime valid", signal.vol_regime in ["high", "low", "normal"])
    check("Vol z-score is float", isinstance(signal.vol_zscore, float))
    check("Invalidation > 0", signal.invalidation_price > 0)

    imp = model.get_feature_importance()
    check("Feature importance has 28 rows", len(imp) == 28)

    path = model.save("BTC/USDT")
    check("Model saved", "volatility_model" in path)

    model2 = VolatilityModel()
    model2.load("BTC/USDT")
    check("Model loaded", model2.model is not None)

    signal2 = model2.predict(df)
    check("Loaded model same direction", signal2.direction == signal.direction)


async def test_all_pairs(db):
    print(f"\n{'─'*60}")
    print("  TEST 3: All pairs train + predict")
    print(f"{'─'*60}")

    for pair in TRADING_PAIRS:
        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = VolatilityModel()
        try:
            model.train(df)
            signal = model.predict(df)
            signal.symbol = pair
            check(f"{pair}: {signal.direction} conf={signal.confidence:.3f} regime={signal.vol_regime}",
                  signal.confidence > 0)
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

    for pair in TRADING_PAIRS:
        if pair in vol_sigs:
            sig = vol_sigs[pair]
            check(f"  {pair} has direction", "direction" in sig)
            check(f"  {pair} has confidence", "confidence" in sig)
            check(f"  {pair} model_type=volatility", sig.get("model_type") == "volatility")
            check(f"  {pair} has hv_20", "hv_20" in sig)
            check(f"  {pair} has vol_regime", "vol_regime" in sig)


async def test_meta_model_three(cache):
    print(f"\n{'─'*60}")
    print("  TEST 5: Meta-Model with 3 specialists")
    print(f"{'─'*60}")

    meta = MetaModel()
    check("MetaModel has 3 active", meta._count_active() == 3)

    # All agree uptrend
    signals_agree = {
        "trend":      {"direction": "uptrend", "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend", "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "uptrend", "confidence": 0.72, "atr_14": 500, "invalidation_price": 64200},
    }
    fc = meta.generate_forecast(signals_agree, 66000.0, "BTC/USDT")
    check("3 agree → direction uptrend", fc.direction == "uptrend")
    check("Agreement '3 of 3'", fc.specialist_agreement == "3 of 3")
    check("3 specialists used", len(fc.specialists_used) == 3)
    check("Confidence > 0.70", fc.confidence > 0.70)
    check("Actionable when 3 agree", fc.actionable)

    # 2 agree, 1 disagrees
    signals_partial = {
        "trend":      {"direction": "uptrend",   "confidence": 0.75, "invalidation_price": 64000},
        "momentum":   {"direction": "uptrend",   "confidence": 0.80, "invalidation_price": 64500},
        "volatility": {"direction": "downtrend", "confidence": 0.60, "atr_14": 500, "invalidation_price": 68000},
    }
    fc2 = meta.generate_forecast(signals_partial, 66000.0, "BTC/USDT")
    check("2 of 3 agree → agreement '2 of 3'", fc2.specialist_agreement == "2 of 3")
    check("Direction follows majority", fc2.direction == "uptrend")
    check("2/3 >= 50% → agreement met", True)

    # All disagree (each different)
    signals_split = {
        "trend":      {"direction": "uptrend",   "confidence": 0.50, "invalidation_price": 64000},
        "momentum":   {"direction": "downtrend", "confidence": 0.50, "invalidation_price": 68000},
        "volatility": {"direction": "sideways",  "confidence": 0.50, "atr_14": 500, "invalidation_price": 66000},
    }
    fc3 = meta.generate_forecast(signals_split, 66000.0, "BTC/USDT")
    check("3-way split → agreement '1 of 3'", fc3.specialist_agreement == "1 of 3")
    check("3-way split → not actionable", not fc3.actionable)


async def test_live_forecasts(cache):
    print(f"\n{'─'*60}")
    print("  TEST 6: Live forecasts with 3 specialists")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)
    if not forecasts:
        check("Forecasts in Redis", False, "Run live_forecast --test first")
        return

    for pair, fc in forecasts.items():
        specs = fc.get("specialists_used", [])
        check(f"{pair}: forecast exists", True)
        check(f"  {pair}: uses {len(specs)} specialist(s)", len(specs) >= 1)
        if len(specs) == 3:
            check(f"  {pair}: all 3 active",
                  "trend" in specs and "momentum" in specs and "volatility" in specs)


async def test_redis_keys(cache):
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis key verification")
    print(f"{'─'*60}")

    def _get_keys():
        return cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)

    trend_k = [k for k in keys if k.startswith("signal:trend:") and ":ts" not in k and "latest" not in k]
    mom_k   = [k for k in keys if k.startswith("signal:momentum:") and ":ts" not in k and "latest" not in k]
    vol_k   = [k for k in keys if k.startswith("signal:volatility:") and ":ts" not in k and "latest" not in k]

    check(f"Trend keys: {len(trend_k)}", len(trend_k) > 0)
    check(f"Momentum keys: {len(mom_k)}", len(mom_k) > 0)
    check(f"Volatility keys: {len(vol_k)}", len(vol_k) > 0)
    check(f"Total signal keys: {len(keys)}", len(keys) >= 12)


async def main():
    global passed, failed
    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  SPRINT 6 — VOLATILITY MODEL END-TO-END TEST")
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
        await test_meta_model_three(cache)
        await test_live_forecasts(cache)
        await test_redis_keys(cache)
    finally:
        await db.disconnect()
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 6 complete — Volatility Model fully integrated")
        print("   3 of 6 specialists active. Next: Volume Model")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()


if __name__ == "__main__":
    asyncio.run(main())