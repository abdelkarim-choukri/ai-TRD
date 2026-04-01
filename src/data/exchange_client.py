"""
exchange_client.py — Data Layer
Calls HTX REST API directly using requests library.
Bypasses ccxt entirely to avoid the blocked /v2/reference/currencies endpoint.
HTX public market data endpoints are accessible in China.
Location: src/data/exchange_client.py
"""

import logging
import asyncio
from typing import Optional
import requests
import pandas as pd
from dotenv import load_dotenv
import os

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

# HTX REST API base URL — accessible in China
HTX_BASE = "https://api.huobi.pro"

# Map ccxt-style timeframes to HTX API period strings
TIMEFRAME_MAP = {
    "1m":  "1min",
    "5m":  "5min",
    "15m": "15min",
    "30m": "30min",
    "1h":  "60min",
    "4h":  "4hour",
    "1d":  "1day",
    "1w":  "1week",
}


class ExchangeClient:
    """
    Calls HTX REST API directly — no ccxt, no load_markets(), no geo-blocking.
    All methods are async using asyncio.to_thread() to stay non-blocking.
    """

    def __init__(self) -> None:
        self.session: Optional[requests.Session] = None
        self.trading_pairs: list[str] = os.getenv(
            "TRADING_PAIRS", "BTC/USDT"
        ).split(",")
        self.primary_tf: str = os.getenv("PRIMARY_TIMEFRAME", "1h")
        self.secondary_tf: str = os.getenv("SECONDARY_TIMEFRAME", "4h")

    def _symbol_to_htx(self, symbol: str) -> str:
        """
        Converts ccxt-style symbol to HTX format.
        Example: 'BTC/USDT' -> 'btcusdt'
        """
        return symbol.replace("/", "").lower()

    async def connect(self) -> None:
        """
        Initialises HTTP session and verifies HTX connection
        by fetching current BTC price.
        """
        try:
            def _init():
                session = requests.Session()
                session.timeout = 30
                # Test with BTC ticker
                url = f"{HTX_BASE}/market/detail/merged"
                resp = session.get(url, params={"symbol": "btcusdt"})
                data = resp.json()
                if data.get("status") != "ok":
                    raise ConnectionError(f"HTX API error: {data}")
                price = data["tick"]["close"]
                return session, price

            self.session, btc_price = await asyncio.to_thread(_init)
            logger.info("Connected to HTX REST API successfully")
            logger.info(f"BTC/USDT current price: {btc_price}")
            logger.info(f"Trading pairs: {self.trading_pairs}")

        except Exception as e:
            logger.error(f"Failed to connect to exchange: {e}")
            raise

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 500
    ) -> pd.DataFrame:
        """
        Fetches OHLCV (Open, High, Low, Close, Volume) candles from HTX.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            timeframe: Candle size e.g. '1h', '4h', '1d'
            limit: Number of candles (max 2000 for HTX)

        Returns:
            DataFrame indexed by timestamp with OHLCV columns
        """
        try:
            htx_symbol = self._symbol_to_htx(symbol)
            htx_period = TIMEFRAME_MAP.get(timeframe, "60min")

            def _fetch():
                url = f"{HTX_BASE}/market/history/kline"
                resp = self.session.get(url, params={
                    "symbol": htx_symbol,
                    "period": htx_period,
                    "size": min(limit, 2000),
                })
                return resp.json()

            data = await asyncio.to_thread(_fetch)

            if data.get("status") != "ok":
                raise ValueError(f"HTX API error: {data}")

            # HTX returns newest candle first — reverse for chronological order
            candles = list(reversed(data["data"]))

            df = pd.DataFrame(candles)
            # HTX uses 'id' for timestamp (Unix seconds), rename to match our schema
            df["timestamp"] = pd.to_datetime(df["id"], unit="s")
            df = df.rename(columns={
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "vol": "volume"  # HTX uses 'vol' not 'volume'
            })
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            df.set_index("timestamp", inplace=True)

            logger.info(f"Fetched {len(df)} candles for {symbol} {timeframe}")
            return df

        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
            raise

    async def fetch_order_book(
        self,
        symbol: str,
        depth: int = 20
    ) -> dict:
        """
        Fetches order book — buy (bid) and sell (ask) orders at each price level.
        Used by the Volume model to measure buying/selling pressure.

        Args:
            symbol: Trading pair e.g. 'BTC/USDT'
            depth: Number of price levels on each side (5, 10, or 20)

        Returns:
            Dict with 'bids' and 'asks' — each a list of [price, quantity]
        """
        try:
            htx_symbol = self._symbol_to_htx(symbol)

            def _fetch():
                url = f"{HTX_BASE}/market/depth"
                resp = self.session.get(url, params={
                    "symbol": htx_symbol,
                    "depth": depth,
                    "type": "step0",  # step0 = no price aggregation
                })
                return resp.json()

            data = await asyncio.to_thread(_fetch)

            if data.get("status") != "ok":
                raise ValueError(f"HTX API error: {data}")

            order_book = {
                "bids": data["tick"]["bids"],  # [[price, qty], ...]
                "asks": data["tick"]["asks"],  # [[price, qty], ...]
            }

            logger.info(
                f"Fetched order book for {symbol} — "
                f"{len(order_book['bids'])} bids, "
                f"{len(order_book['asks'])} asks"
            )
            return order_book

        except Exception as e:
            logger.error(f"Failed to fetch order book for {symbol}: {e}")
            raise

    async def fetch_ticker(self, symbol: str) -> dict:
        """
        Fetches current price and 24h statistics for a symbol.

        Returns:
            Dict with last price, 24h high/low, volume etc.
        """
        try:
            htx_symbol = self._symbol_to_htx(symbol)

            def _fetch():
                url = f"{HTX_BASE}/market/detail/merged"
                resp = self.session.get(url, params={"symbol": htx_symbol})
                return resp.json()

            data = await asyncio.to_thread(_fetch)

            if data.get("status") != "ok":
                raise ValueError(f"HTX API error: {data}")

            tick = data["tick"]
            ticker = {
                "symbol":  symbol,
                "last":    tick["close"],
                "high":    tick["high"],
                "low":     tick["low"],
                "volume":  tick["vol"],
                "open":    tick["open"],
            }

            logger.info(f"{symbol} current price: {ticker['last']}")
            return ticker

        except Exception as e:
            logger.error(f"Failed to fetch ticker for {symbol}: {e}")
            raise

    async def disconnect(self) -> None:
        """Closes the HTTP session cleanly."""
        if self.session:
            self.session.close()
            self.session = None
            logger.info("Exchange connection closed")


async def main() -> None:
    """
    Day 3 verification script.
    Confirms live OHLCV and order book data for all 4 trading pairs.
    """
    client = ExchangeClient()

    try:
        await client.connect()

        for pair in client.trading_pairs:
            # Fetch OHLCV candles
            df = await client.fetch_ohlcv(pair, client.primary_tf, limit=10)
            print(f"\n{pair} — Last 3 candles ({client.primary_tf}):")
            print(df.tail(3))

            # Fetch order book
            ob = await client.fetch_order_book(pair)
            best_bid = ob['bids'][0][0]  # highest buy order price
            best_ask = ob['asks'][0][0]  # lowest sell order price
            spread = best_ask - best_bid  # gap between buy and sell price
            print(f"Best bid: {best_bid} | Best ask: {best_ask} | Spread: {spread:.4f}")

    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())