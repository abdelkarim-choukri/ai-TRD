"""
cache.py — Data Layer
Handles Redis caching for real-time market data.
Redis stores the latest price and order book data in memory
so models can read it instantly without hitting the database.
Location: src/data/cache.py
"""

import logging
import asyncio
import json
from typing import Optional
import redis
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()

logger = logging.getLogger(__name__)


class RedisCache:
    """
    Manages real-time data caching in Redis (in-memory data store).
    Data written here expires automatically — it is always fresh.
    Models read from here for real-time signals.
    Models read from TimescaleDB for historical/training data.
    """

    def __init__(self) -> None:
        self.client: Optional[redis.Redis] = None
        self.ttl: int = 300  # seconds before cached data expires (5 minutes)

    async def connect(self) -> None:
        """
        Connects to Redis and verifies with a PING.
        """
        try:
            def _connect():
                client = redis.Redis(
                    host=os.getenv("REDIS_HOST", "localhost"),
                    port=int(os.getenv("REDIS_PORT", 6380)),
                    db=int(os.getenv("REDIS_DB", 0)),
                    decode_responses=True,  # Return strings not bytes
                )
                client.ping()  # Raises exception if Redis is not running
                return client

            self.client = await asyncio.to_thread(_connect)
            logger.info("Connected to Redis successfully")

        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise

    async def set_ticker(self, symbol: str, ticker: dict) -> None:
        """
        Stores the latest price ticker for a symbol.
        Key format: ticker:BTC/USDT
        Expires after self.ttl seconds.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            ticker: Dict with last price, high, low, volume
        """
        try:
            def _set():
                key = f"ticker:{symbol}"
                self.client.setex(
                    key,
                    self.ttl,
                    json.dumps(ticker)
                )

            await asyncio.to_thread(_set)
            logger.debug(f"Cached ticker for {symbol}: {ticker['last']}")

        except Exception as e:
            logger.error(f"Failed to cache ticker for {symbol}: {e}")
            raise

    async def get_ticker(self, symbol: str) -> Optional[dict]:
        """
        Retrieves the latest cached ticker for a symbol.
        Returns None if the cache has expired or key does not exist.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'

        Returns:
            Dict with ticker data or None if not cached
        """
        try:
            def _get():
                key = f"ticker:{symbol}"
                data = self.client.get(key)
                return json.loads(data) if data else None

            return await asyncio.to_thread(_get)

        except Exception as e:
            logger.error(f"Failed to get ticker for {symbol}: {e}")
            return None

    async def set_order_book(self, symbol: str, order_book: dict) -> None:
        """
        Stores the latest order book snapshot for a symbol.
        Key format: orderbook:BTC/USDT

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            order_book: Dict with bids and asks lists
        """
        try:
            def _set():
                key = f"orderbook:{symbol}"
                # Store only top 5 levels to keep Redis memory small
                slim = {
                    "bids": order_book["bids"][:5],
                    "asks": order_book["asks"][:5],
                }
                self.client.setex(key, self.ttl, json.dumps(slim))

            await asyncio.to_thread(_set)
            logger.debug(f"Cached order book for {symbol}")

        except Exception as e:
            logger.error(f"Failed to cache order book for {symbol}: {e}")
            raise

    async def get_order_book(self, symbol: str) -> Optional[dict]:
        """
        Retrieves the latest cached order book for a symbol.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'

        Returns:
            Dict with bids and asks or None if not cached
        """
        try:
            def _get():
                key = f"orderbook:{symbol}"
                data = self.client.get(key)
                return json.loads(data) if data else None

            return await asyncio.to_thread(_get)

        except Exception as e:
            logger.error(f"Failed to get order book for {symbol}: {e}")
            return None

    async def set_latest_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame
    ) -> None:
        """
        Stores the last 50 candles for a symbol/timeframe in Redis.
        Models use this for real-time signal generation without
        hitting TimescaleDB on every request.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            timeframe: Candle size e.g. '1h'
            df: DataFrame with OHLCV data
        """
        try:
            def _set():
                key = f"ohlcv:{symbol}:{timeframe}"
                # Store last 50 candles as JSON
                data = df.tail(50).reset_index()
                data["timestamp"] = data["timestamp"].astype(str)
                self.client.setex(
                    key,
                    self.ttl,
                    json.dumps(data.to_dict(orient="records"))
                )

            await asyncio.to_thread(_set)
            logger.debug(f"Cached OHLCV for {symbol} {timeframe}")

        except Exception as e:
            logger.error(f"Failed to cache OHLCV for {symbol}: {e}")
            raise

    async def get_latest_ohlcv(
        self,
        symbol: str,
        timeframe: str
    ) -> Optional[pd.DataFrame]:
        """
        Retrieves the latest cached OHLCV candles.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            timeframe: Candle size e.g. '1h'

        Returns:
            DataFrame with OHLCV data or None if not cached
        """
        try:
            def _get():
                key = f"ohlcv:{symbol}:{timeframe}"
                data = self.client.get(key)
                return json.loads(data) if data else None

            records = await asyncio.to_thread(_get)
            if not records:
                return None

            df = pd.DataFrame(records)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)
            return df

        except Exception as e:
            logger.error(f"Failed to get OHLCV for {symbol}: {e}")
            return None

    async def get_all_keys(self) -> list[str]:
        """Returns all keys currently in Redis — useful for debugging."""
        def _get():
            return self.client.keys("*")
        return await asyncio.to_thread(_get)

    async def disconnect(self) -> None:
        """Closes the Redis connection cleanly."""
        if self.client:
            self.client.close()
            self.client = None
            logger.info("Redis connection closed")


async def main() -> None:
    """
    Day 5 verification script.
    Tests all Redis cache operations end to end.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

    from src.data.exchange_client import ExchangeClient

    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    cache = RedisCache()
    exchange = ExchangeClient()

    try:
        await cache.connect()
        await exchange.connect()

        for pair in exchange.trading_pairs:
            # Cache ticker
            ticker = await exchange.fetch_ticker(pair)
            await cache.set_ticker(pair, ticker)

            # Cache order book
            ob = await exchange.fetch_order_book(pair)
            await cache.set_order_book(pair, ob)

            # Cache OHLCV
            df = await exchange.fetch_ohlcv(pair, exchange.primary_tf, limit=50)
            await cache.set_latest_ohlcv(pair, exchange.primary_tf, df)

        # Verify reads
        print("\n--- Verification: Reading from Redis ---")

        btc_ticker = await cache.get_ticker("BTC/USDT")
        print(f"BTC/USDT cached price: {btc_ticker['last']}")

        btc_ob = await cache.get_order_book("BTC/USDT")
        print(f"BTC/USDT cached order book — "
              f"best bid: {btc_ob['bids'][0][0]}, "
              f"best ask: {btc_ob['asks'][0][0]}")

        btc_ohlcv = await cache.get_latest_ohlcv("BTC/USDT", "1h")
        print(f"BTC/USDT cached candles: {len(btc_ohlcv)} rows")
        print(btc_ohlcv.tail(3))

        # Show all keys in Redis
        keys = await cache.get_all_keys()
        print(f"\nAll Redis keys ({len(keys)} total):")
        for k in sorted(keys):
            print(f"  {k}")

        print("\n✅ Day 5 complete — Redis cache layer working")

    finally:
        await cache.disconnect()
        await exchange.disconnect()


if __name__ == "__main__":
    asyncio.run(main())