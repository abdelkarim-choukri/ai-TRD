"""
database.py — Data Layer
Handles all TimescaleDB (time-series optimised PostgreSQL) operations.
Creates tables for OHLCV candles and order book snapshots.
Stores and retrieves market data for model training and backtesting.
Location: src/data/database.py
"""

import logging
import asyncio
from typing import Optional
import psycopg2
import psycopg2.extras
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()

logger = logging.getLogger(__name__)


class Database:
    """
    Manages all TimescaleDB operations.
    Uses psycopg2 (PostgreSQL Python driver) wrapped in asyncio.to_thread()
    to stay non-blocking.
    """

    def __init__(self) -> None:
        self.conn: Optional[psycopg2.extensions.connection] = None
        self.db_config = {
            "host":     os.getenv("DB_HOST", "localhost"),
            "port":     int(os.getenv("DB_PORT", 5432)),
            "dbname":   os.getenv("DB_NAME", "crypto_trading"),
            "user":     os.getenv("DB_USER", "postgres"),
            "password": os.getenv("DB_PASSWORD", "postgres"),
        }

    async def connect(self) -> None:
        """
        Opens connection to TimescaleDB and creates tables if they
        do not exist yet.
        """
        try:
            def _connect():
                conn = psycopg2.connect(**self.db_config)
                return conn

            self.conn = await asyncio.to_thread(_connect)
            logger.info("Connected to TimescaleDB successfully")
            await self._create_tables()

        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

    async def _create_tables(self) -> None:
        """
        Creates the OHLCV and order book tables if they don't exist.
        Converts them to TimescaleDB hypertables (time-series optimised tables).
        A hypertable automatically partitions data by time for fast queries.
        """
        def _create():
            with self.conn.cursor() as cur:

                # OHLCV table — one row per candle per symbol per timeframe
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS ohlcv (
                        timestamp   TIMESTAMPTZ NOT NULL,
                        symbol      TEXT        NOT NULL,
                        timeframe   TEXT        NOT NULL,
                        open        DOUBLE PRECISION,
                        high        DOUBLE PRECISION,
                        low         DOUBLE PRECISION,
                        close       DOUBLE PRECISION,
                        volume      DOUBLE PRECISION,
                        PRIMARY KEY (timestamp, symbol, timeframe)
                    );
                """)

                # Convert to TimescaleDB hypertable if not already
                cur.execute("""
                    SELECT create_hypertable(
                        'ohlcv', 'timestamp',
                        if_not_exists => TRUE
                    );
                """)

                # Order book snapshots table — periodic snapshots of bids/asks
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS order_book_snapshots (
                        timestamp   TIMESTAMPTZ NOT NULL,
                        symbol      TEXT        NOT NULL,
                        best_bid    DOUBLE PRECISION,
                        best_ask    DOUBLE PRECISION,
                        spread      DOUBLE PRECISION,
                        bid_depth   DOUBLE PRECISION,
                        ask_depth   DOUBLE PRECISION,
                        imbalance   DOUBLE PRECISION,
                        PRIMARY KEY (timestamp, symbol)
                    );
                """)

                cur.execute("""
                    SELECT create_hypertable(
                        'order_book_snapshots', 'timestamp',
                        if_not_exists => TRUE
                    );
                """)

                self.conn.commit()
                logger.info("Tables created and hypertables confirmed")

        await asyncio.to_thread(_create)

    async def save_ohlcv(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str
    ) -> None:
        """
        Saves OHLCV candles to TimescaleDB.
        Uses INSERT ... ON CONFLICT DO NOTHING to avoid duplicate rows.

        Args:
            df: DataFrame with OHLCV data indexed by timestamp
            symbol: Trading pair e.g. 'BTC/USDT'
            timeframe: Candle size e.g. '1h'
        """
        try:
            def _save():
                with self.conn.cursor() as cur:
                    rows = []
                    for ts, row in df.iterrows():
                        rows.append((
                            ts, symbol, timeframe,
                            row["open"], row["high"],
                            row["low"], row["close"], row["volume"]
                        ))

                    psycopg2.extras.execute_values(
                        cur,
                        """
                        INSERT INTO ohlcv
                            (timestamp, symbol, timeframe, open, high, low, close, volume)
                        VALUES %s
                        ON CONFLICT (timestamp, symbol, timeframe) DO NOTHING
                        """,
                        rows
                    )
                    self.conn.commit()
                    return len(rows)

            count = await asyncio.to_thread(_save)
            logger.info(f"Saved {count} candles for {symbol} {timeframe}")

        except Exception as e:
            logger.error(f"Failed to save OHLCV for {symbol}: {e}")
            raise

    async def save_order_book_snapshot(
        self,
        symbol: str,
        order_book: dict
    ) -> None:
        """
        Saves a snapshot of the order book to TimescaleDB.
        Calculates key metrics from raw bids/asks.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            order_book: Dict with 'bids' and 'asks' lists
        """
        try:
            bids = order_book["bids"]  # [[price, qty], ...]
            asks = order_book["asks"]  # [[price, qty], ...]

            best_bid = bids[0][0]
            best_ask = asks[0][0]
            spread = best_ask - best_bid

            # Total volume on each side of the book
            bid_depth = sum(b[1] for b in bids)
            ask_depth = sum(a[1] for a in asks)

            # Imbalance = how much more buying vs selling pressure
            # Positive = more buyers, Negative = more sellers
            total = bid_depth + ask_depth
            imbalance = (bid_depth - ask_depth) / total if total > 0 else 0

            def _save():
                with self.conn.cursor() as cur:
                    cur.execute("""
                        INSERT INTO order_book_snapshots
                            (timestamp, symbol, best_bid, best_ask,
                             spread, bid_depth, ask_depth, imbalance)
                        VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (timestamp, symbol) DO NOTHING
                    """, (
                        symbol, best_bid, best_ask,
                        spread, bid_depth, ask_depth, imbalance
                    ))
                    self.conn.commit()

            await asyncio.to_thread(_save)
            logger.info(
                f"Saved order book snapshot for {symbol} — "
                f"imbalance: {imbalance:.3f}"
            )

        except Exception as e:
            logger.error(f"Failed to save order book for {symbol}: {e}")
            raise

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 500
    ) -> pd.DataFrame:
        """
        Retrieves stored OHLCV candles from TimescaleDB.
        Used by models to fetch training and inference data.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            timeframe: Candle size e.g. '1h'
            limit: Number of most recent candles to return

        Returns:
            DataFrame with OHLCV columns indexed by timestamp
        """
        try:
            def _fetch():
                with self.conn.cursor() as cur:
                    cur.execute("""
                        SELECT timestamp, open, high, low, close, volume
                        FROM ohlcv
                        WHERE symbol = %s AND timeframe = %s
                        ORDER BY timestamp DESC
                        LIMIT %s
                    """, (symbol, timeframe, limit))
                    rows = cur.fetchall()
                return rows

            rows = await asyncio.to_thread(_fetch)

            df = pd.DataFrame(
                rows,
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
            df.set_index("timestamp", inplace=True)
            df.sort_index(inplace=True)  # Oldest first

            logger.info(
                f"Retrieved {len(df)} candles for {symbol} {timeframe} from DB"
            )
            return df

        except Exception as e:
            logger.error(f"Failed to retrieve OHLCV for {symbol}: {e}")
            raise

    async def disconnect(self) -> None:
        """Closes the database connection cleanly."""
        if self.conn:
            self.conn.close()
            self.conn = None
            logger.info("Database connection closed")


async def main() -> None:
    """
    Day 4 verification script.
    Connects to DB, creates tables, saves test data, retrieves it back.
    """
    from src.data.exchange_client import ExchangeClient

    db = Database()
    exchange = ExchangeClient()

    try:
        # Connect both
        await db.connect()
        await exchange.connect()

        # Fetch and save data for all pairs and both timeframes
        for pair in exchange.trading_pairs:
            for tf in [exchange.primary_tf, exchange.secondary_tf]:
                # Fetch from exchange
                df = await exchange.fetch_ohlcv(pair, tf, limit=100)

                # Save to TimescaleDB
                await db.save_ohlcv(df, pair, tf)

            # Save order book snapshot
            ob = await exchange.fetch_order_book(pair)
            await db.save_order_book_snapshot(pair, ob)

        # Verify by reading back from DB
        print("\n--- Verification: Reading BTC/USDT 1h from DB ---")
        stored = await db.fetch_ohlcv("BTC/USDT", "1h", limit=5)
        print(stored)
        print(f"\nTotal rows stored: {len(stored)}")
        print("✅ Day 4 complete — data pipeline writing to TimescaleDB")

    finally:
        await db.disconnect()
        await exchange.disconnect()


if __name__ == "__main__":
    asyncio.run(main())