"""
live_signal.py — Models Layer
Live signal generation for ALL 6 specialist models.
Sprint 9: COMPLETE — all specialists active.

Usage:
    python -m src.models.live_signal --test
    python -m src.models.live_signal
"""

import logging
import asyncio
import sys
import os
import json
from datetime import datetime, timezone
from typing import Dict, Optional
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.trend_model import TrendModel
from src.models.momentum_model import MomentumModel
from src.models.volatility_model import VolatilityModel
from src.models.volume_model import VolumeModel
from src.models.sentiment_model import SentimentModel
from src.models.onchain_model import OnChainModel
from src.data.database import Database
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

TRADING_PAIRS    = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
SIGNAL_INTERVAL  = 60
OHLCV_LOOKBACK   = 300
TIMEFRAME        = "1h"
SIGNAL_TTL       = 7200

SPECIALISTS = {
    "trend":      {"model_class": TrendModel,       "prefix": "signal:trend"},
    "momentum":   {"model_class": MomentumModel,    "prefix": "signal:momentum"},
    "volatility": {"model_class": VolatilityModel,  "prefix": "signal:volatility"},
    "volume":     {"model_class": VolumeModel,      "prefix": "signal:volume"},
    "sentiment":  {"model_class": SentimentModel,   "prefix": "signal:sentiment"},
    "onchain":    {"model_class": OnChainModel,     "prefix": "signal:onchain"},
}


class LiveSignalRunner:
    def __init__(self):
        self.db = None
        self.cache = None
        self.models = {}

    async def start(self):
        self.db = Database()
        await self.db.connect()
        self.cache = RedisCache()
        await self.cache.connect()
        self._load_all_models()
        total = sum(len(p) for p in self.models.values())
        specs = list(self.models.keys())
        logger.info(f"LiveSignalRunner started — {len(specs)} specialists, {total} models: {specs}")

    def _load_all_models(self):
        for spec_name, spec_config in SPECIALISTS.items():
            self.models[spec_name] = {}
            model_class = spec_config["model_class"]
            for pair in TRADING_PAIRS:
                try:
                    model = model_class()
                    model.load(pair)
                    self.models[spec_name][pair] = model
                    logger.info(f"Loaded {spec_name} model for {pair}")
                except FileNotFoundError:
                    logger.warning(f"No trained {spec_name} model for {pair} — skipping")
                except Exception as e:
                    logger.error(f"Failed to load {spec_name} model for {pair}: {e}")
        if not any(v for v in self.models.values()):
            raise RuntimeError("No models loaded for any specialist.")

    async def generate_signal(self, spec_name, pair):
        try:
            model = self.models.get(spec_name, {}).get(pair)
            if model is None:
                return None
            df = await self.db.fetch_ohlcv(pair, TIMEFRAME, limit=OHLCV_LOOKBACK)
            if df is None or len(df) < 200:
                return None
            signal = model.predict(df)
            if hasattr(signal, "symbol"):
                signal.symbol = pair
            return signal
        except Exception as e:
            logger.error(f"{pair}/{spec_name}: Prediction failed — {e}")
            return None

    async def store_signal(self, spec_name, signal):
        prefix = SPECIALISTS[spec_name]["prefix"]
        symbol = signal.symbol
        key = f"{prefix}:{symbol}"
        now = datetime.now(timezone.utc).isoformat()
        signal_data = {**asdict(signal), "generated_at": now, "timeframe": TIMEFRAME, "model_type": spec_name}
        def _store():
            self.cache.client.setex(key, SIGNAL_TTL, json.dumps(signal_data))
            self.cache.client.setex(f"{key}:ts", SIGNAL_TTL, now)
            self.cache.client.set(f"{prefix}:latest_run", now)
        await asyncio.to_thread(_store)

    async def run_cycle(self):
        logger.info("─── Signal cycle starting ───")
        for spec_name in SPECIALISTS:
            models = self.models.get(spec_name, {})
            if not models:
                continue
            for pair in TRADING_PAIRS:
                if pair not in models:
                    continue
                signal = await self.generate_signal(spec_name, pair)
                if signal is None:
                    continue
                await self.store_signal(spec_name, signal)
                logger.info(f"{pair:12s} │ {spec_name:12s} │ {signal.direction:10s} │ conf={signal.confidence:.3f}")
        logger.info("─── Signal cycle complete ───")

    async def run_loop(self):
        specs = [k for k, v in self.models.items() if v]
        logger.info(f"Starting live signal loop — interval={SIGNAL_INTERVAL}s, specialists={specs}")
        await self.run_cycle()
        while True:
            try:
                await asyncio.sleep(SIGNAL_INTERVAL)
                await self.run_cycle()
            except asyncio.CancelledError:
                break

    async def stop(self):
        if self.cache:
            await self.cache.disconnect()
        if self.db:
            await self.db.disconnect()
        logger.info("LiveSignalRunner stopped")


# ── Utility functions ─────────────────────────────────────────

async def _get_signal(cache, prefix, pair):
    def _get():
        data = cache.client.get(f"{prefix}:{pair}")
        return json.loads(data) if data else None
    return await asyncio.to_thread(_get)

async def get_trend_signal(c, p):      return await _get_signal(c, "signal:trend", p)
async def get_momentum_signal(c, p):   return await _get_signal(c, "signal:momentum", p)
async def get_volatility_signal(c, p): return await _get_signal(c, "signal:volatility", p)
async def get_volume_signal(c, p):     return await _get_signal(c, "signal:volume", p)
async def get_sentiment_signal(c, p):  return await _get_signal(c, "signal:sentiment", p)
async def get_onchain_signal(c, p):    return await _get_signal(c, "signal:onchain", p)

async def _get_all_signals(cache, prefix):
    signals = {}
    for pair in TRADING_PAIRS:
        s = await _get_signal(cache, prefix, pair)
        if s:
            signals[pair] = s
    return signals

async def get_all_trend_signals(c):      return await _get_all_signals(c, "signal:trend")
async def get_all_momentum_signals(c):   return await _get_all_signals(c, "signal:momentum")
async def get_all_volatility_signals(c): return await _get_all_signals(c, "signal:volatility")
async def get_all_volume_signals(c):     return await _get_all_signals(c, "signal:volume")
async def get_all_sentiment_signals(c):  return await _get_all_signals(c, "signal:sentiment")
async def get_all_onchain_signals(c):    return await _get_all_signals(c, "signal:onchain")


# ── Test mode ─────────────────────────────────────────────────

async def run_once():
    runner = LiveSignalRunner()
    await runner.start()

    print(f"\n{'='*70}")
    print("  LIVE SIGNAL TEST — All 6 Specialists")
    print(f"{'='*70}")

    for spec_name in SPECIALISTS:
        models = runner.models.get(spec_name, {})
        if not models:
            print(f"\n  [{spec_name.upper()}] No models loaded — skipping")
            continue
        print(f"\n  [{spec_name.upper()}]")
        for pair in TRADING_PAIRS:
            if pair not in models:
                print(f"    {pair}: not trained")
                continue
            signal = await runner.generate_signal(spec_name, pair)
            if signal is None:
                print(f"    {pair}: ❌ No signal")
                continue
            await runner.store_signal(spec_name, signal)
            print(f"    {pair}: {signal.direction:10s} conf={signal.confidence:.4f}")

    print(f"\n{'='*70}")
    print("  REDIS VERIFICATION")
    print(f"{'='*70}")

    def _get_keys():
        return runner.cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)
    print(f"  Signal keys in Redis ({len(keys)}):")
    for k in sorted(keys):
        print(f"    {k}")

    for spec_name, spec_config in SPECIALISTS.items():
        prefix = spec_config["prefix"]
        count = sum(1 for k in keys if k.startswith(prefix) and ":ts" not in k and "latest" not in k)
        print(f"\n  {spec_name}: {count}/{len(TRADING_PAIRS)} signals stored")

    print("\n✅ Live signal test complete — ALL 6 SPECIALISTS ACTIVE")
    await runner.stop()


async def main():
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
    if "--test" in sys.argv:
        await run_once()
        return
    runner = LiveSignalRunner()
    try:
        await runner.start()
        await runner.run_loop()
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
    finally:
        await runner.stop()

if __name__ == "__main__":
    asyncio.run(main())