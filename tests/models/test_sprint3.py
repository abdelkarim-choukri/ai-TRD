"""
test_sprint3.py — Tests
Sprint 3 end-to-end validation.
Runs the full chain: signals → Meta-Model → forecasts → Redis.

Tests:
  1. MetaModel unit test — verify forecast output structure
  2. Signal freshness — check Sprint 2 signals exist in Redis
  3. Live forecast — generate and store forecasts for all pairs
  4. Forecast retrieval — read back from Redis and validate
  5. JSON contract — verify forecast matches the system spec

Usage:
    cd ~/crypto-trading-ai
    python -m tests.models.test_sprint3

Prerequisites:
    - Pipeline must have run at least once (data in DB)
    - Live signal runner must have run at least once (signals in Redis)
    OR run them before this test:
      python -m src.models.live_signal --test
"""

import logging
import asyncio
import sys
import os
import json
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.meta_model import MetaModel, Forecast, DIRECTION_UP, DIRECTION_DOWN, DIRECTION_SIDE
from src.models.live_signal import get_all_trend_signals, TRADING_PAIRS
from src.models.live_forecast import (
    LiveForecastRunner,
    get_all_forecasts,
    get_forecast,
)
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

# Track test results
passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    """Simple test assertion with tracking."""
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        msg = f"  ❌ {name}"
        if detail:
            msg += f" — {detail}"
        print(msg)


async def test_unit_meta_model() -> None:
    """Test 1: MetaModel produces valid Forecast from synthetic signals."""
    print(f"\n{'─'*60}")
    print("  TEST 1: MetaModel unit test (synthetic signals)")
    print(f"{'─'*60}")

    meta = MetaModel()

    # Simulate a trend signal
    fake_trend = {
        "symbol":             "BTC/USDT",
        "direction":          "uptrend",
        "confidence":         0.82,
        "strength":           28.5,
        "invalidation_price": 64000.0,
        "ema_21":             66500.0,
        "ema_50":             66000.0,
        "adx":                28.5,
        "model_type":         "trend",
    }

    signals = {"trend": fake_trend}
    forecast = meta.generate_forecast(
        signals=signals,
        current_price=66800.0,
        symbol="BTC/USDT",
    )

    # Validate output type
    check("Forecast is Forecast type", isinstance(forecast, Forecast))

    # Validate all required fields exist
    d = forecast.to_dict()
    required_fields = [
        "symbol", "forecast_price", "current_price", "direction",
        "time_horizon", "confidence", "price_range",
        "invalidation_price", "specialist_agreement",
        "specialists_used", "actionable", "generated_at",
        "meta_model_version",
    ]
    for field in required_fields:
        check(f"Field '{field}' exists", field in d, f"Missing from forecast")

    # Validate values
    check("Symbol is BTC/USDT", forecast.symbol == "BTC/USDT")
    check("Direction is uptrend", forecast.direction == "uptrend")
    check("Confidence > 0", forecast.confidence > 0)
    check("Confidence <= 1", forecast.confidence <= 1.0)
    check("Forecast price > current (uptrend)", forecast.forecast_price > 66800.0)
    check("Price range is list of 2", len(forecast.price_range) == 2)
    check("Price range low < high", forecast.price_range[0] < forecast.price_range[1])
    check("Invalidation < current (uptrend)", forecast.invalidation_price < 66800.0)
    check("Time horizon is '6h'", forecast.time_horizon == "6h")
    check("Agreement is '1 of 1'", forecast.specialist_agreement == "1 of 1")
    check("'trend' in specialists_used", "trend" in forecast.specialists_used)
    check("Actionable is True (conf 0.82 >= 0.70)", forecast.actionable is True)
    check("Version is v1_weighted_avg", forecast.meta_model_version == "v1_weighted_avg")

    # Test with low confidence — should NOT be actionable
    fake_low = {**fake_trend, "confidence": 0.45}
    forecast_low = meta.generate_forecast(
        signals={"trend": fake_low},
        current_price=66800.0,
        symbol="BTC/USDT",
    )
    check("Low confidence (0.45) → not actionable", forecast_low.actionable is False)

    # Test downtrend
    fake_down = {**fake_trend, "direction": "downtrend", "confidence": 0.75}
    forecast_down = meta.generate_forecast(
        signals={"trend": fake_down},
        current_price=66800.0,
        symbol="BTC/USDT",
    )
    check("Downtrend forecast price < current", forecast_down.forecast_price < 66800.0)
    check("Downtrend invalidation > current", forecast_down.invalidation_price > 66800.0)

    # Test sideways
    fake_side = {**fake_trend, "direction": "sideways", "confidence": 0.80}
    forecast_side = meta.generate_forecast(
        signals={"trend": fake_side},
        current_price=66800.0,
        symbol="BTC/USDT",
    )
    check("Sideways forecast price == current", forecast_side.forecast_price == 66800.0)

    # Test empty signals
    forecast_empty = meta.generate_forecast(
        signals={},
        current_price=66800.0,
        symbol="BTC/USDT",
    )
    check("Empty signals → not actionable", forecast_empty.actionable is False)
    check("Empty signals → confidence 0", forecast_empty.confidence == 0.0)

    # Test JSON serialization
    json_str = json.dumps(forecast.to_dict())
    parsed   = json.loads(json_str)
    check("Forecast serializes to valid JSON", isinstance(parsed, dict))
    check("JSON round-trip preserves symbol", parsed["symbol"] == "BTC/USDT")


async def test_signal_freshness(cache: RedisCache) -> None:
    """Test 2: Check that Sprint 2 signals exist in Redis."""
    print(f"\n{'─'*60}")
    print("  TEST 2: Signal freshness (Sprint 2 signals in Redis)")
    print(f"{'─'*60}")

    signals = await get_all_trend_signals(cache)

    check(
        f"Trend signals found: {len(signals)}/{len(TRADING_PAIRS)}",
        len(signals) > 0,
        "Run 'python -m src.models.live_signal --test' first"
    )

    for pair in TRADING_PAIRS:
        has_signal = pair in signals
        check(f"Signal exists: {pair}", has_signal)

        if has_signal:
            sig = signals[pair]
            check(
                f"  {pair} has direction field",
                "direction" in sig,
            )
            check(
                f"  {pair} has confidence field",
                "confidence" in sig,
            )
            check(
                f"  {pair} direction is valid",
                sig.get("direction") in ["uptrend", "downtrend", "sideways"],
            )


async def test_live_forecasts(runner: LiveForecastRunner) -> None:
    """Test 3: Generate forecasts from real signals."""
    print(f"\n{'─'*60}")
    print("  TEST 3: Live forecast generation")
    print(f"{'─'*60}")

    for pair in TRADING_PAIRS:
        forecast = await runner.generate_forecast(pair)

        if forecast is None:
            check(f"{pair} forecast generated", False, "No price or signals")
            continue

        check(f"{pair} forecast generated", True)
        check(
            f"  {pair} symbol correct",
            forecast.symbol == pair,
        )
        check(
            f"  {pair} confidence in [0, 1]",
            0 <= forecast.confidence <= 1,
        )
        check(
            f"  {pair} forecast_price > 0",
            forecast.forecast_price > 0,
        )
        check(
            f"  {pair} price_range valid",
            forecast.price_range[0] <= forecast.price_range[1],
        )

        # Store it for Test 4
        await runner._store_forecast(forecast)


async def test_redis_storage(cache: RedisCache) -> None:
    """Test 4: Verify forecasts stored and retrievable from Redis."""
    print(f"\n{'─'*60}")
    print("  TEST 4: Redis forecast storage and retrieval")
    print(f"{'─'*60}")

    forecasts = await get_all_forecasts(cache)

    check(
        f"Forecasts in Redis: {len(forecasts)}/{len(TRADING_PAIRS)}",
        len(forecasts) > 0,
    )

    for pair in TRADING_PAIRS:
        fc = await get_forecast(cache, pair)
        has_fc = fc is not None
        check(f"Forecast retrievable: {pair}", has_fc)

        if has_fc:
            # Verify JSON contract matches system spec
            check(f"  {pair} has 'forecast_price'", "forecast_price" in fc)
            check(f"  {pair} has 'time_horizon'", "time_horizon" in fc)
            check(f"  {pair} has 'confidence'", "confidence" in fc)
            check(f"  {pair} has 'price_range'", "price_range" in fc)
            check(f"  {pair} has 'invalidation_price'", "invalidation_price" in fc)
            check(f"  {pair} has 'specialist_agreement'", "specialist_agreement" in fc)
            check(f"  {pair} has 'actionable'", "actionable" in fc)

    # Check forecast keys
    def _get_keys():
        return cache.client.keys("forecast:*")

    keys = await asyncio.to_thread(_get_keys)
    check(f"Forecast keys in Redis: {len(keys)}", len(keys) >= len(TRADING_PAIRS))


async def test_json_contract(cache: RedisCache) -> None:
    """Test 5: Verify forecast JSON matches the exact system spec."""
    print(f"\n{'─'*60}")
    print("  TEST 5: JSON contract validation")
    print(f"{'─'*60}")

    fc = await get_forecast(cache, "BTC/USDT")
    if fc is None:
        check("BTC/USDT forecast available", False, "No forecast in Redis")
        return

    check("BTC/USDT forecast available", True)

    # The system spec says the Meta-Model output format is:
    # {
    #   "forecast_price": 46800,
    #   "time_horizon": "12h",
    #   "confidence": 0.78,
    #   "price_range": [45900, 47400],
    #   "invalidation_price": 43800,
    #   "specialist_agreement": "4 of 6"
    # }
    # Our v1 extends this with extra fields — check all original fields exist

    check("forecast_price is float", isinstance(fc["forecast_price"], (int, float)))
    check("time_horizon is string", isinstance(fc["time_horizon"], str))
    check("confidence is float", isinstance(fc["confidence"], (int, float)))
    check("price_range is list", isinstance(fc["price_range"], list))
    check("price_range has 2 elements", len(fc["price_range"]) == 2)
    check("invalidation_price is float", isinstance(fc["invalidation_price"], (int, float)))
    check("specialist_agreement is string", isinstance(fc["specialist_agreement"], str))
    check("specialist_agreement format 'N of M'", " of " in fc["specialist_agreement"])

    # Our extensions
    check("Has 'symbol'", "symbol" in fc)
    check("Has 'current_price'", "current_price" in fc)
    check("Has 'direction'", "direction" in fc)
    check("Has 'actionable'", "actionable" in fc)
    check("Has 'specialists_used'", "specialists_used" in fc)
    check("Has 'meta_model_version'", "meta_model_version" in fc)

    print(f"\n  Example output (BTC/USDT):")
    print(json.dumps(fc, indent=2))


async def main() -> None:
    """
    Sprint 3 end-to-end test suite.
    """
    global passed, failed

    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    # Suppress noisy logs during tests
    logging.getLogger("src.models.meta_model").setLevel(logging.WARNING)

    print(f"\n{'='*60}")
    print("  SPRINT 3 — META-MODEL END-TO-END TEST")
    print(f"{'='*60}")

    # Test 1: Unit test (no Redis needed)
    await test_unit_meta_model()

    # Tests 2-5: Need Redis + signals
    cache = RedisCache()
    await cache.connect()

    runner = LiveForecastRunner()
    await runner.start()

    try:
        await test_signal_freshness(cache)
        await test_live_forecasts(runner)
        await test_redis_storage(cache)
        await test_json_contract(cache)
    finally:
        await runner.stop()
        await cache.disconnect()

    # Summary
    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 3 complete — Meta-Model v1 fully validated")
        print("   Next: Sprint 4 — Trade Agent")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review output above")

    print()


if __name__ == "__main__":
    asyncio.run(main())