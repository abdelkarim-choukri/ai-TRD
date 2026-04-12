"""
Real Data Pipeline — Sprint 11
=================================
Async pipeline that periodically fetches real external data
and stores it in Redis for the signal runners to consume.

Runs as a 4th concurrent loop alongside the existing pipeline:
  - Ticker loop (5s)      — existing
  - Order book loop (10s) — existing
  - OHLCV loop (60s)      — existing
  - Real data loop (300s) — NEW (this module)

Run: python -m src.data.real_data_pipeline

Or integrate into existing pipeline.py by adding:
    from src.data.real_data_pipeline import real_data_loop
    asyncio.gather(...existing_loops..., real_data_loop())
"""

import asyncio
import json
import logging
import os
import time

from typing import Any
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Config
REAL_DATA_INTERVAL = int(os.getenv('REAL_DATA_INTERVAL', '300'))  # 5 minutes
TRADING_PAIRS = os.getenv('TRADING_PAIRS', 'BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT').split(',')

# Lazy imports
_redis_client = None
_real_data_client = None


def _get_redis():
    global _redis_client
    if _redis_client is None:
        import redis
        host = os.getenv('REDIS_HOST', 'localhost')
        port = int(os.getenv('REDIS_PORT', '6380'))
        db = int(os.getenv('REDIS_DB', '0'))
        _redis_client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
    return _redis_client


def _get_client():
    global _real_data_client
    if _real_data_client is None:
        from src.data import real_data_client
        _real_data_client = real_data_client
    return _real_data_client


def store_real_data(pair: str, data: dict[str, Any]) -> None:
    """Store real data in Redis with TTL."""
    r = _get_redis()
    pair_key = pair.replace("/", "_").lower()

    # Store each data source separately for flexibility
    ttl = REAL_DATA_INTERVAL * 3  # 3x interval as TTL

    for source, value in data.items():
        if value is None:
            continue

        key = f"real_data:{pair_key}:{source}"
        try:
            r.setex(key, ttl, json.dumps(value, default=str))
        except Exception as e:
            logger.error(f"Failed to store {key}: {e}")

    # Store timestamp
    r.setex(f"real_data:{pair_key}:last_update", ttl, str(time.time()))

    logger.debug(f"Stored real data for {pair}: {len(data)} sources")


def get_real_data(pair: str) -> dict[str, Any]:
    """Retrieve real data from Redis."""
    r = _get_redis()
    pair_key = pair.replace("/", "_").lower()

    sources = ["funding_rates", "open_interest", "fear_greed", "global_market", "hashrate"]
    data = {}

    for source in sources:
        key = f"real_data:{pair_key}:{source}"
        try:
            raw = r.get(key)
            if raw:
                data[source] = json.loads(raw)
            else:
                data[source] = None
        except Exception as e:
            logger.error(f"Failed to read {key}: {e}")
            data[source] = None

    return data


async def fetch_and_store_pair(pair: str) -> None:
    """Fetch all real data for one pair and store in Redis."""
    client = _get_client()

    try:
        data = await client.async_fetch_all_real_data(pair)
        store_real_data(pair, data)

        available = sum(1 for v in data.values() if v is not None)
        logger.info(f"Real data updated for {pair}: {available}/5 sources")

    except Exception as e:
        logger.error(f"Failed to fetch real data for {pair}: {e}")


async def real_data_loop() -> None:
    """
    Main loop: fetch real data for all pairs every REAL_DATA_INTERVAL seconds.

    Fear & Greed and CoinGecko global are pair-independent, so they're
    fetched once and shared across all pairs.
    """
    client = _get_client()

    logger.info(
        f"Real data pipeline started — interval={REAL_DATA_INTERVAL}s, "
        f"pairs={[p.strip() for p in TRADING_PAIRS]}"
    )

    while True:
        try:
            cycle_start = time.time()

            # Fetch pair-independent data once
            fg_data = await client.async_fetch_fear_greed(30)
            global_data = await client.async_fetch_global_market()
            hashrate = await client.async_fetch_hashrate()

            # Fetch pair-specific data + combine with shared data
            for pair in TRADING_PAIRS:
                pair = pair.strip()
                contract = pair.replace("/", "-")

                try:
                    funding = await client.async_fetch_funding_rate(contract)
                    oi = await client.async_fetch_open_interest(contract)

                    data = {
                        "funding_rates": funding,
                        "open_interest": oi,
                        "fear_greed": fg_data,
                        "global_market": global_data,
                        "hashrate": hashrate,
                    }

                    store_real_data(pair, data)

                    available = sum(1 for v in data.values() if v is not None)
                    logger.info(f"  {pair}: {available}/5 sources OK")

                except Exception as e:
                    logger.error(f"  {pair}: failed — {e}")

            cycle_time = time.time() - cycle_start
            logger.info(f"Real data cycle complete in {cycle_time:.1f}s")

            # Wait for next cycle
            sleep_time = max(1, REAL_DATA_INTERVAL - cycle_time)
            await asyncio.sleep(sleep_time)

        except asyncio.CancelledError:
            logger.info("Real data pipeline shutting down")
            break
        except Exception as e:
            logger.error(f"Real data pipeline error: {e}")
            await asyncio.sleep(30)  # Wait 30s before retry


async def main():
    """Standalone runner."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
    )
    await real_data_loop()


if __name__ == "__main__":
    asyncio.run(main())
