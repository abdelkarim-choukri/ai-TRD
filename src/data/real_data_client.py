"""
Real External Data Client — Sprint 11
=======================================
Fetches REAL market data from external APIs that are confirmed
accessible from China without VPN:

- HTX Derivatives API (api.hbdm.com) — funding rates, open interest
- Alternative.me — Fear & Greed Index
- CoinGecko — BTC dominance, global market metrics
- CryptoCompare — cross-exchange prices
- Blockchain.info — real on-chain hashrate

Replaces ALL synthetic proxies from Sprint 8-9 with actual data.
Uses requests + asyncio.to_thread() per project standards.

Fits into: src/data/ alongside exchange_client.py, database.py, cache.py
"""

import asyncio
import logging
import os
import time
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from typing import Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Timeouts
REQUEST_TIMEOUT = int(os.getenv('REAL_DATA_TIMEOUT', '10'))

# Rate limiting — simple per-source cooldown
_last_call: dict[str, float] = {}
_MIN_INTERVAL = 2.0  # seconds between calls to same source


def _rate_limit(source: str) -> None:
    """Simple rate limiter per data source."""
    now = time.time()
    last = _last_call.get(source, 0)
    wait = _MIN_INTERVAL - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_call[source] = time.time()


def _safe_get(url: str, source: str, params: dict = None) -> Optional[dict]:
    """Safe HTTP GET with timeout, rate limiting, and error handling."""
    _rate_limit(source)
    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT, verify=False)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout:
        logger.warning(f"Timeout fetching {source}: {url}")
        return None
    except requests.exceptions.ConnectionError:
        logger.warning(f"Connection error fetching {source}: {url}")
        return None
    except requests.exceptions.HTTPError as e:
        logger.warning(f"HTTP error fetching {source}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error fetching {source}: {e}")
        return None


# ================================================================
# HTX DERIVATIVES API — Funding Rates & Open Interest
# ================================================================

def fetch_funding_rate_history(
    contract_code: str = "BTC-USDT",
    page_size: int = 50,
    use_linear: bool = True,
) -> Optional[list[dict]]:
    """
    Fetch historical funding rates from HTX perpetual swaps.

    Args:
        contract_code: e.g. "BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT"
        page_size: Number of funding rate records (max ~50 per page)
        use_linear: True for USDT-margined, False for coin-margined

    Returns:
        List of dicts with keys: funding_rate, funding_time, contract_code, etc.
        Most recent first.
    """
    if use_linear:
        base = "https://api.hbdm.com/linear-swap-api/v1/swap_historical_funding_rate"
    else:
        base = "https://api.hbdm.com/swap-api/v1/swap_historical_funding_rate"
        # Coin-margined uses format like "BTC-USD" not "BTC-USDT"
        contract_code = contract_code.replace("-USDT", "-USD")

    params = {
        "contract_code": contract_code,
        "page_index": 1,
        "page_size": page_size,
    }

    data = _safe_get(base, "htx_funding", params)
    if data and data.get("status") == "ok" and data.get("data"):
        records = data["data"].get("data", [])
        logger.info(f"Funding rates for {contract_code}: {len(records)} records")
        return records

    logger.warning(f"No funding rate data for {contract_code}")
    return None


def fetch_open_interest(
    contract_code: str = "BTC-USDT",
) -> Optional[dict]:
    """
    Fetch current open interest for a USDT-margined perpetual swap.

    Returns:
        Dict with volume (contracts), amount (coin), value (USDT), etc.
    """
    url = "https://api.hbdm.com/linear-swap-api/v1/swap_open_interest"
    params = {"contract_code": contract_code}

    data = _safe_get(url, "htx_oi", params)
    if data and data.get("status") == "ok" and data.get("data"):
        oi = data["data"][0] if data["data"] else None
        if oi:
            logger.info(f"OI for {contract_code}: {oi.get('volume', 0)} contracts")
        return oi

    logger.warning(f"No OI data for {contract_code}")
    return None


def fetch_contract_info(
    contract_code: str = "BTC-USDT",
) -> Optional[dict]:
    """Fetch perpetual swap contract details (price limits, status)."""
    url = "https://api.hbdm.com/linear-swap-api/v1/swap_contract_info"
    params = {"contract_code": contract_code}

    data = _safe_get(url, "htx_contract", params)
    if data and data.get("status") == "ok" and data.get("data"):
        return data["data"][0] if data["data"] else None
    return None


def fetch_perp_market_depth(
    contract_code: str = "BTC-USDT",
    depth_type: str = "step0",
) -> Optional[dict]:
    """
    Fetch perpetual swap order book depth.

    Returns:
        Dict with 'bids' and 'asks' arrays.
    """
    url = "https://api.hbdm.com/linear-swap-ex/market/depth"
    params = {"contract_code": contract_code, "type": depth_type}

    data = _safe_get(url, "htx_perp_depth", params)
    if data and data.get("status") == "ok" and data.get("tick"):
        return data["tick"]
    return None


def fetch_perp_kline(
    contract_code: str = "BTC-USDT",
    period: str = "1hour",
    size: int = 50,
) -> Optional[list[dict]]:
    """Fetch perpetual swap OHLCV candles."""
    url = "https://api.hbdm.com/linear-swap-ex/market/history/kline"
    params = {
        "contract_code": contract_code,
        "period": period,
        "size": size,
    }

    data = _safe_get(url, "htx_perp_kline", params)
    if data and data.get("status") == "ok" and data.get("data"):
        return data["data"]
    return None


# ================================================================
# FEAR & GREED INDEX — alternative.me
# ================================================================

def fetch_fear_greed_index(limit: int = 30) -> Optional[list[dict]]:
    """
    Fetch Crypto Fear & Greed Index history.

    Args:
        limit: Number of days of history (0 = all available)

    Returns:
        List of dicts with: value (0-100), value_classification, timestamp
        Most recent first.
    """
    url = "https://api.alternative.me/fng/"
    params = {"limit": limit, "format": "json"}

    data = _safe_get(url, "fear_greed", params)
    if data and data.get("data"):
        records = data["data"]
        logger.info(f"Fear & Greed: {len(records)} days, latest={records[0].get('value')}")
        return records

    logger.warning("No Fear & Greed data")
    return None


# ================================================================
# COINGECKO — Global Market Data
# ================================================================

def fetch_coingecko_global() -> Optional[dict]:
    """
    Fetch global crypto market metrics from CoinGecko.

    Returns:
        Dict with: total_market_cap, total_volume, market_cap_percentage (dominance),
        market_cap_change_percentage_24h_usd, etc.
    """
    url = "https://api.coingecko.com/api/v3/global"

    data = _safe_get(url, "coingecko_global")
    if data and data.get("data"):
        gd = data["data"]
        btc_dom = gd.get("market_cap_percentage", {}).get("btc", 0)
        logger.info(f"CoinGecko global: BTC dominance={btc_dom:.2f}%")
        return gd

    logger.warning("No CoinGecko global data")
    return None


def fetch_coingecko_price(
    coin_ids: str = "bitcoin,ethereum,solana,binancecoin",
) -> Optional[dict]:
    """
    Fetch current prices from CoinGecko (cross-reference with HTX).

    Returns:
        Dict like {'bitcoin': {'usd': 66900}, 'ethereum': {'usd': 2000}, ...}
    """
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {
        "ids": coin_ids,
        "vs_currencies": "usd",
        "include_24hr_change": "true",
        "include_24hr_vol": "true",
    }

    data = _safe_get(url, "coingecko_price", params)
    if data:
        logger.info(f"CoinGecko prices: {len(data)} coins")
        return data

    logger.warning("No CoinGecko price data")
    return None


# ================================================================
# CRYPTOCOMPARE — Cross-Exchange Prices
# ================================================================

def fetch_cryptocompare_price(
    symbols: list[str] = None,
) -> Optional[dict]:
    """
    Fetch prices from CryptoCompare (independent price source).

    Returns:
        Dict like {'BTC': {'USD': 66900}, 'ETH': {'USD': 2000}, ...}
    """
    if symbols is None:
        symbols = ["BTC", "ETH", "SOL", "BNB"]

    url = "https://min-api.cryptocompare.com/data/pricemulti"
    params = {
        "fsyms": ",".join(symbols),
        "tsyms": "USD",
    }

    data = _safe_get(url, "cryptocompare", params)
    if data and not data.get("Response") == "Error":
        logger.info(f"CryptoCompare prices: {list(data.keys())}")
        return data

    logger.warning("No CryptoCompare data")
    return None


# ================================================================
# BLOCKCHAIN.INFO — Real On-Chain Data
# ================================================================

def fetch_btc_hashrate() -> Optional[float]:
    """Fetch real BTC network hashrate from blockchain.info."""
    url = "https://blockchain.info/q/hashrate"

    try:
        _rate_limit("blockchain_info")
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, verify=False)
        resp.raise_for_status()
        hashrate = float(resp.text.strip())
        logger.info(f"BTC hashrate: {hashrate:.0f}")
        return hashrate
    except Exception as e:
        logger.warning(f"Failed to fetch hashrate: {e}")
        return None


def fetch_btc_difficulty() -> Optional[float]:
    """Fetch real BTC mining difficulty."""
    url = "https://blockchain.info/q/getdifficulty"

    try:
        _rate_limit("blockchain_info")
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, verify=False)
        resp.raise_for_status()
        return float(resp.text.strip())
    except Exception as e:
        logger.warning(f"Failed to fetch difficulty: {e}")
        return None


def fetch_btc_unconfirmed_txs() -> Optional[int]:
    """Fetch number of unconfirmed BTC transactions (mempool size)."""
    url = "https://blockchain.info/q/unconfirmedcount"

    try:
        _rate_limit("blockchain_info")
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, verify=False)
        resp.raise_for_status()
        return int(resp.text.strip())
    except Exception as e:
        logger.warning(f"Failed to fetch unconfirmed txs: {e}")
        return None


# ================================================================
# ASYNC WRAPPERS — for pipeline integration
# ================================================================

async def async_fetch_funding_rate(contract_code: str = "BTC-USDT", **kwargs):
    return await asyncio.to_thread(fetch_funding_rate_history, contract_code, **kwargs)

async def async_fetch_open_interest(contract_code: str = "BTC-USDT"):
    return await asyncio.to_thread(fetch_open_interest, contract_code)

async def async_fetch_fear_greed(limit: int = 30):
    return await asyncio.to_thread(fetch_fear_greed_index, limit)

async def async_fetch_global_market():
    return await asyncio.to_thread(fetch_coingecko_global)

async def async_fetch_hashrate():
    return await asyncio.to_thread(fetch_btc_hashrate)

async def async_fetch_all_real_data(pair: str = "BTC/USDT") -> dict[str, Any]:
    """
    Fetch ALL real external data for a given pair.
    Runs all fetches concurrently for speed.

    Returns dict with all data sources keyed by name.
    """
    contract = pair.replace("/", "-")  # BTC/USDT -> BTC-USDT

    results = await asyncio.gather(
        async_fetch_funding_rate(contract),
        async_fetch_open_interest(contract),
        async_fetch_fear_greed(30),
        async_fetch_global_market(),
        async_fetch_hashrate(),
        return_exceptions=True,
    )

    data = {}
    keys = ["funding_rates", "open_interest", "fear_greed", "global_market", "hashrate"]
    for key, result in zip(keys, results):
        if isinstance(result, Exception):
            logger.error(f"Error fetching {key}: {result}")
            data[key] = None
        else:
            data[key] = result

    available = sum(1 for v in data.values() if v is not None)
    logger.info(f"Real data for {pair}: {available}/{len(data)} sources available")

    return data


# ================================================================
# QUICK TEST — run as module
# ================================================================

if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    print("\n=== Testing Real Data Client ===\n")

    # Funding rates
    fr = fetch_funding_rate_history("BTC-USDT", page_size=5)
    if fr:
        print(f"✓ Funding rates: {len(fr)} records")
        print(f"  Latest: {fr[0]['funding_rate']} at {fr[0].get('funding_time', 'N/A')}")
    else:
        print("✗ Funding rates failed")

    # Open interest
    oi = fetch_open_interest("BTC-USDT")
    if oi:
        print(f"✓ Open interest: {oi.get('volume', 0)} contracts")
    else:
        print("✗ Open interest failed")

    # Fear & Greed
    fg = fetch_fear_greed_index(3)
    if fg:
        print(f"✓ Fear & Greed: {fg[0]['value']} ({fg[0]['value_classification']})")
    else:
        print("✗ Fear & Greed failed")

    # CoinGecko
    gd = fetch_coingecko_global()
    if gd:
        print(f"✓ BTC dominance: {gd['market_cap_percentage']['btc']:.2f}%")
    else:
        print("✗ CoinGecko failed")

    # Hashrate
    hr = fetch_btc_hashrate()
    if hr:
        print(f"✓ BTC hashrate: {hr:.0f}")
    else:
        print("✗ Hashrate failed")

    print("\n=== Done ===")
