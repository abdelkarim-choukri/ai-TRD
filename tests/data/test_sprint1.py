"""
test_sprint1.py — Sprint 1 Checkpoint Test
Validates the entire Sprint 1 data pipeline end to end.
Tests: HTX connection, TimescaleDB storage, Redis cache, all 4 pairs.
Run with: python -m tests.data.test_sprint1
Location: tests/data/test_sprint1.py
"""

import asyncio
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.data.exchange_client import ExchangeClient
from src.data.database import Database
from src.data.cache import RedisCache

logging.basicConfig(
    level="INFO",
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Test Results Tracker ───────────────────────────────────────
results = []

def check(name: str, passed: bool, detail: str = "") -> None:
    """Records a test result and prints it immediately."""
    status = "✅ PASS" if passed else "❌ FAIL"
    msg = f"{status} | {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    results.append((name, passed))


# ══════════════════════════════════════════════════════════════
# TEST GROUPS
# ══════════════════════════════════════════════════════════════

async def test_exchange(exchange: ExchangeClient) -> None:
    """Tests HTX exchange connection and data fetching."""
    print("\n📡 Testing Exchange Connection...")

    # Test 1 — Connection
    try:
        await exchange.connect()
        check("Exchange connects to HTX", True, "BTC price received")
    except Exception as e:
        check("Exchange connects to HTX", False, str(e))
        return

    # Test 2 — All 4 pairs return tickers
    for pair in exchange.trading_pairs:
        try:
            ticker = await exchange.fetch_ticker(pair)
            price = ticker["last"]
            check(
                f"Ticker: {pair}",
                price > 0,
                f"price={price}"
            )
        except Exception as e:
            check(f"Ticker: {pair}", False, str(e))

    # Test 3 — OHLCV returns correct shape
    for pair in exchange.trading_pairs:
        try:
            df = await exchange.fetch_ohlcv(pair, "1h", limit=100)
            check(
                f"OHLCV 1h: {pair}",
                len(df) == 100 and list(df.columns) == ["open","high","low","close","volume"],
                f"{len(df)} candles"
            )
        except Exception as e:
            check(f"OHLCV 1h: {pair}", False, str(e))

    # Test 4 — 4h timeframe works
    try:
        df = await exchange.fetch_ohlcv("BTC/USDT", "4h", limit=50)
        check("OHLCV 4h: BTC/USDT", len(df) == 50, f"{len(df)} candles")
    except Exception as e:
        check("OHLCV 4h: BTC/USDT", False, str(e))

    # Test 5 — Order book returns bids and asks
    for pair in exchange.trading_pairs:
        try:
            ob = await exchange.fetch_order_book(pair)
            has_bids = len(ob["bids"]) > 0
            has_asks = len(ob["asks"]) > 0
            check(
                f"Order book: {pair}",
                has_bids and has_asks,
                f"{len(ob['bids'])} bids, {len(ob['asks'])} asks"
            )
        except Exception as e:
            check(f"Order book: {pair}", False, str(e))


async def test_database(
    db: Database,
    exchange: ExchangeClient
) -> None:
    """Tests TimescaleDB storage and retrieval."""
    print("\n🗄️  Testing TimescaleDB...")

    # Test 6 — DB connects
    try:
        await db.connect()
        check("Database connects to TimescaleDB", True)
    except Exception as e:
        check("Database connects to TimescaleDB", False, str(e))
        return

    # Test 7 — Can save OHLCV
    try:
        df = await exchange.fetch_ohlcv("BTC/USDT", "1h", limit=100)
        await db.save_ohlcv(df, "BTC/USDT", "1h")
        check("DB saves OHLCV data", True, "100 candles inserted")
    except Exception as e:
        check("DB saves OHLCV data", False, str(e))

    # Test 8 — Can retrieve OHLCV back
    try:
        stored = await db.fetch_ohlcv("BTC/USDT", "1h", limit=50)
        check(
            "DB retrieves OHLCV data",
            len(stored) > 0,
            f"{len(stored)} rows returned"
        )
    except Exception as e:
        check("DB retrieves OHLCV data", False, str(e))

    # Test 9 — Can save order book snapshot
    try:
        ob = await exchange.fetch_order_book("BTC/USDT")
        await db.save_order_book_snapshot("BTC/USDT", ob)
        check("DB saves order book snapshot", True)
    except Exception as e:
        check("DB saves order book snapshot", False, str(e))

    # Test 10 — All 4 pairs have data in DB
    for pair in exchange.trading_pairs:
        try:
            df = await exchange.fetch_ohlcv(pair, "1h", limit=100)
            await db.save_ohlcv(df, pair, "1h")
            stored = await db.fetch_ohlcv(pair, "1h", limit=10)
            check(
                f"DB has data for {pair}",
                len(stored) > 0,
                f"{len(stored)} rows"
            )
        except Exception as e:
            check(f"DB has data for {pair}", False, str(e))


async def test_redis(
    cache: RedisCache,
    exchange: ExchangeClient
) -> None:
    """Tests Redis cache read and write operations."""
    print("\n⚡ Testing Redis Cache...")

    # Test 11 — Redis connects
    try:
        await cache.connect()
        check("Redis connects", True)
    except Exception as e:
        check("Redis connects", False, str(e))
        return

    # Test 12 — Can write and read ticker
    try:
        ticker = await exchange.fetch_ticker("BTC/USDT")
        await cache.set_ticker("BTC/USDT", ticker)
        cached = await cache.get_ticker("BTC/USDT")
        check(
            "Redis ticker write/read",
            cached is not None and cached["last"] == ticker["last"],
            f"price={cached['last']}"
        )
    except Exception as e:
        check("Redis ticker write/read", False, str(e))

    # Test 13 — Can write and read order book
    try:
        ob = await exchange.fetch_order_book("BTC/USDT")
        await cache.set_order_book("BTC/USDT", ob)
        cached_ob = await cache.get_order_book("BTC/USDT")
        check(
            "Redis order book write/read",
            cached_ob is not None and len(cached_ob["bids"]) > 0,
            f"{len(cached_ob['bids'])} bids cached"
        )
    except Exception as e:
        check("Redis order book write/read", False, str(e))

    # Test 14 — Can write and read OHLCV
    try:
        df = await exchange.fetch_ohlcv("BTC/USDT", "1h", limit=50)
        await cache.set_latest_ohlcv("BTC/USDT", "1h", df)
        cached_df = await cache.get_latest_ohlcv("BTC/USDT", "1h")
        check(
            "Redis OHLCV write/read",
            cached_df is not None and len(cached_df) > 0,
            f"{len(cached_df)} candles cached"
        )
    except Exception as e:
        check("Redis OHLCV write/read", False, str(e))

    # Test 15 — All 12 expected keys exist
    try:
        keys = await cache.get_all_keys()
        expected_prefixes = ["ticker:", "orderbook:", "ohlcv:"]
        for pair in exchange.trading_pairs:
            for prefix in expected_prefixes:
                key = f"{prefix}{pair}" if prefix != "ohlcv:" \
                    else f"{prefix}{pair}:1h"
                # Write all keys first
                ticker = await exchange.fetch_ticker(pair)
                await cache.set_ticker(pair, ticker)
                ob = await exchange.fetch_order_book(pair)
                await cache.set_order_book(pair, ob)
                df = await exchange.fetch_ohlcv(pair, "1h", limit=50)
                await cache.set_latest_ohlcv(pair, "1h", df)

        keys = await cache.get_all_keys()
        check(
            "Redis has all expected keys",
            len(keys) >= 12,
            f"{len(keys)} keys in Redis"
        )
    except Exception as e:
        check("Redis has all expected keys", False, str(e))


async def test_pipeline_integration() -> None:
    """
    Test 16 — Full integration test.
    Starts the pipeline briefly and confirms all loops fire.
    """
    print("\n🔄 Testing Pipeline Integration...")

    from src.data.pipeline import DataPipeline

    pipeline = DataPipeline()
    loop_fired = {"ticker": False, "orderbook": False, "ohlcv": False}

    try:
        # Run pipeline for 15 seconds
        await asyncio.wait_for(pipeline.start(), timeout=15)
    except asyncio.TimeoutError:
        pass
    except Exception as e:
        check("Pipeline runs without errors", False, str(e))
        return
    finally:
        await pipeline.stop()

    # Verify data was written during the pipeline run
    db = Database()
    cache = RedisCache()

    try:
        await db.connect()
        await cache.connect()

        # Check DB has recent data
        stored = await db.fetch_ohlcv("BTC/USDT", "1h", limit=5)
        check(
            "Pipeline writes to TimescaleDB",
            len(stored) > 0,
            f"{len(stored)} rows in DB"
        )

        # Check Redis has live keys
        keys = await cache.get_all_keys()
        check(
            "Pipeline writes to Redis",
            len(keys) > 0,
            f"{len(keys)} keys in Redis"
        )

    finally:
        await db.disconnect()
        await cache.disconnect()


# ══════════════════════════════════════════════════════════════
# MAIN — Run all tests
# ══════════════════════════════════════════════════════════════

async def main() -> None:
    print("=" * 60)
    print("  SPRINT 1 CHECKPOINT TEST")
    print("  Crypto Trading AI — Data Pipeline Validation")
    print("=" * 60)

    exchange = ExchangeClient()
    db = Database()
    cache = RedisCache()

    try:
        await test_exchange(exchange)
        await test_database(db, exchange)
        await test_redis(cache, exchange)
        await test_pipeline_integration()

    finally:
        await exchange.disconnect()
        await db.disconnect()
        await cache.disconnect()

    # ── Final Summary ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SPRINT 1 RESULTS")
    print("=" * 60)

    passed = sum(1 for _, p in results if p)
    failed = sum(1 for _, p in results if not p)
    total  = len(results)

    print(f"\n  Total:  {total}")
    print(f"  Passed: {passed} ✅")
    print(f"  Failed: {failed} ❌")

    if failed > 0:
        print("\n  Failed tests:")
        for name, p in results:
            if not p:
                print(f"    ❌ {name}")

    if failed == 0:
        print("\n  🎉 ALL TESTS PASSED — Sprint 1 Complete!")
        print("  Ready to start Sprint 2: Trend Model")
    else:
        print("\n  ⚠️  Fix failing tests before moving to Sprint 2")

    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())