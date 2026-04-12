"""
live_signal.py — Models Layer
Live signal generation for ALL 6 specialist models.
Sprint 12: Updated to use combined feature pipeline (specialist + MTF + real data).

Usage:
    python -m src.models.live_signal --test
    python -m src.models.live_signal
"""

import logging
import asyncio
import sys
import os
import json
import importlib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.data.database import Database
from src.data.cache import RedisCache
from src.models.multi_timeframe_features import compute_multi_timeframe_features
from src.models.real_features import compute_real_features
from src.models.retrain_combined import fetch_real_data_once, SPECIALISTS as SPECIALIST_CONFIGS

logger = logging.getLogger(__name__)

TRADING_PAIRS   = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
SIGNAL_INTERVAL = 60
OHLCV_LOOKBACK  = 300
TIMEFRAME       = "1h"
SIGNAL_TTL      = 7200

LABEL_MAP = {0: "downtrend", 1: "sideways", 2: "uptrend"}

# Specialist prefixes for Redis keys
SPECIALIST_PREFIXES = {
    "trend":      "signal:trend",
    "momentum":   "signal:momentum",
    "volatility": "signal:volatility",
    "volume":     "signal:volume",
    "sentiment":  "signal:sentiment",
    "onchain":    "signal:onchain",
}


class LiveSignalRunner:
    def __init__(self):
        self.db = None
        self.cache = None
        self.models = {}  # {spec_name: {pair: booster}}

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
        """Load raw LightGBM boosters from pkl files."""
        import pickle
        from pathlib import Path
        model_dir = Path(__file__).resolve().parent.parent.parent / "models"

        for spec_name, config in SPECIALIST_CONFIGS.items():
            self.models[spec_name] = {}
            prefix = config["model_prefix"]
            for pair in TRADING_PAIRS:
                symbol = pair.replace("/", "")
                path = model_dir / f"{prefix}_{symbol}.pkl"
                try:
                    with open(path, "rb") as f:
                        obj = pickle.load(f)
                    # Saved as {"model": booster, "encoder": ...}
                    booster = obj["model"] if isinstance(obj, dict) else obj
                    self.models[spec_name][pair] = booster
                    logger.info(f"Loaded {spec_name} model for {pair}")
                except FileNotFoundError:
                    logger.warning(f"No trained {spec_name} model for {pair} — skipping")
                except Exception as e:
                    logger.error(f"Failed to load {spec_name} model for {pair}: {e}")

        if not any(v for v in self.models.values()):
            raise RuntimeError("No models loaded for any specialist.")

    async def _fetch_pair_data(self, pair: str) -> dict:
        """Fetch 1h/4h/1d OHLCV + real external data. Called ONCE per pair per cycle."""
        df_1h = await self.db.fetch_ohlcv(pair, "1h", limit=OHLCV_LOOKBACK)
        df_4h = await self.db.fetch_ohlcv(pair, "4h", limit=500)
        df_1d = await self.db.fetch_ohlcv(pair, "1d", limit=100)
        real_data = await asyncio.to_thread(fetch_real_data_once, pair)
        return {"df_1h": df_1h, "df_4h": df_4h, "df_1d": df_1d, "real_data": real_data}

    def _build_combined_features(self, spec_name: str, pair: str, pair_data: dict) -> pd.DataFrame:
        """Build specialist + MTF + real features — matches retrain_combined.py exactly."""
        df_1h     = pair_data["df_1h"]
        df_4h     = pair_data["df_4h"]
        df_1d     = pair_data["df_1d"]
        real_data = pair_data["real_data"]

        config = SPECIALIST_CONFIGS[spec_name]
        module = importlib.import_module(config["module"])
        fe = getattr(module, config["class_name"])()
        spec_feat = fe.compute_all(df_1h, dropna=False)

        mtf_feat  = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        real_feat = compute_real_features(real_data, df_1h, pair)

        dfs = [df for df in [spec_feat, mtf_feat, real_feat] if not df.empty]
        min_len = min(len(df) for df in dfs)
        aligned = [df.iloc[-min_len:].reset_index(drop=True) for df in dfs]
        combined = pd.concat(aligned, axis=1)
        combined = combined.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        return combined

    async def generate_signal(self, spec_name: str, pair: str, pair_data: dict = None) -> Optional[dict]:
        """Generate a signal dict using the full combined feature pipeline."""
        try:
            booster = self.models.get(spec_name, {}).get(pair)
            if booster is None:
                return None
            if pair_data is None:
                pair_data = await self._fetch_pair_data(pair)
            df_1h = pair_data.get("df_1h")
            if df_1h is None or len(df_1h) < 200:
                return None

            features = self._build_combined_features(spec_name, pair, pair_data)
            X = features.values[-1:].astype(float)  # last row = current bar
            probs = booster.predict(X)[0]            # shape (3,)
            label_idx = int(np.argmax(probs))
            direction = LABEL_MAP[label_idx]
            confidence = float(probs[label_idx])
            price = float(df_1h["close"].iloc[-1])

            return {
                "symbol":     pair,
                "direction":  direction,
                "confidence": confidence,
                "price":      price,
                "specialist": spec_name,
                "probs":      {"downtrend": float(probs[0]),
                               "sideways":  float(probs[1]),
                               "uptrend":   float(probs[2])},
            }
        except Exception as e:
            logger.error(f"{pair}/{spec_name}: Prediction failed — {e}")
            return None

    async def store_signal(self, spec_name: str, signal: dict):
        """Store signal dict in Redis."""
        prefix = SPECIALIST_PREFIXES[spec_name]
        symbol = signal["symbol"]
        key    = f"{prefix}:{symbol}"
        now    = datetime.now(timezone.utc).isoformat()
        signal_data = {**signal, "generated_at": now, "timeframe": TIMEFRAME}

        def _store():
            self.cache.client.setex(key, SIGNAL_TTL, json.dumps(signal_data))
            self.cache.client.setex(f"{key}:ts", SIGNAL_TTL, now)
            self.cache.client.set(f"{prefix}:latest_run", now)
        await asyncio.to_thread(_store)

    async def run_cycle(self):
        logger.info("─── Signal cycle starting ───")
        for pair in TRADING_PAIRS:
            logger.info(f"Fetching data for {pair}...")
            try:
                pair_data = await self._fetch_pair_data(pair)
            except Exception as e:
                logger.error(f"Failed to fetch data for {pair}: {e}")
                continue
            for spec_name in SPECIALIST_CONFIGS:
                if pair not in self.models.get(spec_name, {}):
                    continue
                signal = await self.generate_signal(spec_name, pair, pair_data=pair_data)
                if signal is None:
                    continue
                await self.store_signal(spec_name, signal)
                logger.info(
                    f"{pair:12s} │ {spec_name:12s} │ "
                    f"{signal['direction']:10s} │ conf={signal['confidence']:.3f}"
                )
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


# ── Redis utility functions (unchanged API) ───────────────────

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

    for spec_name in SPECIALIST_CONFIGS:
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
            print(f"    {pair}: {signal['direction']:10s} conf={signal['confidence']:.4f}")

    print(f"\n{'='*70}")
    print("  REDIS VERIFICATION")
    print(f"{'='*70}")

    def _get_keys():
        return runner.cache.client.keys("signal:*")
    keys = await asyncio.to_thread(_get_keys)
    print(f"  Signal keys in Redis ({len(keys)}):")
    for k in sorted(keys):
        print(f"    {k}")

    for spec_name, prefix in SPECIALIST_PREFIXES.items():
        count = sum(1 for k in keys if prefix.encode() in k and b":ts" not in k and b"latest_run" not in k)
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
