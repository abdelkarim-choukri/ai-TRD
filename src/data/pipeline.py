"""
pipeline.py — Data Layer
The main data pipeline runner.
Fetches market data from HTX on a schedule and writes to both:
  - TimescaleDB (permanent historical storage for model training)
  - Redis (real-time cache for live model inference)
Runs continuously until stopped with Ctrl+C.

Sprint 11 change: added 1d (macro) timeframe to OHLCV loop.
Location: src/data/pipeline.py
"""

import logging
import asyncio
from dotenv import load_dotenv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.data.exchange_client import ExchangeClient
from src.data.database import Database
from src.data.cache import RedisCache

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(os.getenv("LOG_FILE", "logs/trading.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# How often to fetch data (seconds)
OHLCV_INTERVAL     = 60   # Fetch new candles every 60 seconds
ORDERBOOK_INTERVAL = 10   # Fetch order book every 10 seconds
TICKER_INTERVAL    = 5    # Fetch ticker every 5 seconds


class DataPipeline:
    """
    Orchestrates all data collection tasks.
    Runs three parallel loops — one per data type — each on its own interval.
    Sprint 11: now collects 1h, 4h, and 1d candles for all pairs.
    """

    def __init__(self) -> None:
        self.exchange = ExchangeClient()
        self.db       = Database()
        self.cache    = RedisCache()
        self.running  = False

    async def start(self) -> None:
        """Connects all services and starts the pipeline loops."""
        logger.info("Starting data pipeline...")

        await self.exchange.connect()
        await self.db.connect()
        await self.cache.connect()

        self.running = True
        logger.info("Data pipeline started — press Ctrl+C to stop")

        # Run all three loops concurrently
        await asyncio.gather(
            self._ticker_loop(),
            self._orderbook_loop(),
            self._ohlcv_loop(),
        )

    async def stop(self) -> None:
        """Stops all loops and closes connections cleanly."""
        self.running = False
        await self.exchange.disconnect()
        await self.db.disconnect()
        await self.cache.disconnect()
        logger.info("Data pipeline stopped cleanly")

    async def _ticker_loop(self) -> None:
        """
        Fetches current price ticker every TICKER_INTERVAL seconds.
        Writes to Redis only — tickers change too fast for DB storage.
        """
        logger.info(f"Ticker loop started — interval: {TICKER_INTERVAL}s")
        while self.running:
            try:
                for pair in self.exchange.trading_pairs:
                    ticker = await self.exchange.fetch_ticker(pair)
                    await self.cache.set_ticker(pair, ticker)

            except Exception as e:
                logger.error(f"Ticker loop error: {e}")

            await asyncio.sleep(TICKER_INTERVAL)

    async def _orderbook_loop(self) -> None:
        """
        Fetches order book snapshot every ORDERBOOK_INTERVAL seconds.
        Writes to Redis (real-time) and TimescaleDB (historical snapshot).
        """
        logger.info(f"Order book loop started — interval: {ORDERBOOK_INTERVAL}s")
        while self.running:
            try:
                for pair in self.exchange.trading_pairs:
                    ob = await self.exchange.fetch_order_book(pair)
                    await self.cache.set_order_book(pair, ob)
                    await self.db.save_order_book_snapshot(pair, ob)

            except Exception as e:
                logger.error(f"Order book loop error: {e}")

            await asyncio.sleep(ORDERBOOK_INTERVAL)

    async def _ohlcv_loop(self) -> None:
        """
        Fetches OHLCV candles every OHLCV_INTERVAL seconds.
        Writes to both Redis (latest 50 candles) and TimescaleDB (all candles).
        Sprint 11: fetches 1h, 4h, and 1d timeframes for all pairs.
        The 1d candle only changes once per day but we check every minute
        so we never miss it.
        """
        logger.info(f"OHLCV loop started — interval: {OHLCV_INTERVAL}s")
        logger.info(f"Timeframes: {self.exchange.primary_tf}, "
                    f"{self.exchange.secondary_tf}, {self.exchange.macro_tf}")
        while self.running:
            try:
                for pair in self.exchange.trading_pairs:
                    for tf in [
                        self.exchange.primary_tf,
                        self.exchange.secondary_tf,
                        self.exchange.macro_tf,
                    ]:
                        df = await self.exchange.fetch_ohlcv(
                            pair, tf, limit=100
                        )
                        await self.db.save_ohlcv(df, pair, tf)
                        await self.cache.set_latest_ohlcv(pair, tf, df)

            except Exception as e:
                logger.error(f"OHLCV loop error: {e}")

            await asyncio.sleep(OHLCV_INTERVAL)


async def main() -> None:
    """
    Runs the pipeline indefinitely until Ctrl+C.
    Sprint 11: removed 30-second test timeout — pipeline now runs permanently.
    """
    pipeline = DataPipeline()

    try:
        await pipeline.start()

    except KeyboardInterrupt:
        logger.info("Stopped by user")

    finally:
        await pipeline.stop()


if __name__ == "__main__":
    asyncio.run(main())
