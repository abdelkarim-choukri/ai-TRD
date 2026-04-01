"""
live_forecast.py — Models Layer
Sprint 3: Live forecast generation.
Connects the Meta-Model to the pipeline by:
  1. Reading specialist signals from Redis
  2. Getting current price from Redis ticker cache
  3. Running MetaModel.generate_forecast()
  4. Storing forecast in Redis for the Trade Agent (Sprint 4)

Where it fits:
    Pipeline → DB/Redis → LiveSignalRunner → Redis signals
                                                   ↓
                          LiveForecastRunner (this) → MetaModel → Redis forecasts
                                                                       ↓
                                                              Trade Agent (Sprint 4)

Usage:
    cd ~/crypto-trading-ai

    # Test mode — single cycle, print results, exit:
    python -m src.models.live_forecast --test

    # Live mode — continuous loop (run alongside pipeline + signal runner):
    Terminal 1: python -m src.data.pipeline
    Terminal 2: python -m src.models.live_signal
    Terminal 3: python -m src.models.live_forecast
"""

import logging
import asyncio
import os
import sys
import json
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.meta_model import MetaModel, Forecast
from src.models.live_signal import (
    get_all_trend_signals,
    TRADING_PAIRS,
)
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
FORECAST_INTERVAL    = 60       # seconds between forecast cycles
FORECAST_TTL         = 7200     # Redis TTL — 2 hours
FORECAST_KEY_PREFIX  = "forecast"

# Map specialist types to their Redis key prefixes
SIGNAL_PREFIXES = {
    "trend":      "signal:trend",
    "momentum":   "signal:momentum",
    "volatility": "signal:volatility",
    "volume":     "signal:volume",
    "sentiment":  "signal:sentiment",
    "onchain":    "signal:onchain",
}


class LiveForecastRunner:
    """
    Async loop that generates forecasts from specialist signals.
    Reads signals from Redis, runs Meta-Model, stores forecasts back.
    """

    def __init__(self) -> None:
        self.cache:      Optional[RedisCache] = None
        self.meta_model: MetaModel            = MetaModel()

    async def start(self) -> None:
        """Connects to Redis."""
        self.cache = RedisCache()
        await self.cache.connect()
        logger.info("LiveForecastRunner started")

    async def _get_current_price(self, pair: str) -> Optional[float]:
        """
        Gets latest price from Redis ticker cache.
        Falls back to trend signal's EMA if ticker is expired.
        """
        def _get():
            data = self.cache.client.get(f"ticker:{pair}")
            return json.loads(data) if data else None

        ticker = await asyncio.to_thread(_get)
        if ticker and "last" in ticker:
            return float(ticker["last"])

        # Fallback: use close from trend signal
        def _get_signal():
            data = self.cache.client.get(f"signal:trend:{pair}")
            return json.loads(data) if data else None

        signal = await asyncio.to_thread(_get_signal)
        if signal and "ema_21" in signal:
            logger.warning(f"{pair}: Ticker expired, using EMA-21 as price proxy")
            return float(signal["ema_21"])

        return None

    async def _get_specialist_signals(
        self, pair: str
    ) -> Dict[str, dict]:
        """
        Reads all available specialist signals for a pair from Redis.
        Returns dict keyed by specialist name.
        Currently only 'trend' will have data.
        """
        signals = {}

        for spec_name, prefix in SIGNAL_PREFIXES.items():
            key = f"{prefix}:{pair}"

            def _get(k=key):
                data = self.cache.client.get(k)
                return json.loads(data) if data else None

            signal = await asyncio.to_thread(_get)
            if signal is not None:
                signals[spec_name] = signal

        return signals

    async def _store_forecast(self, forecast: Forecast) -> None:
        """
        Stores forecast in Redis for the Trade Agent.

        Keys:
            forecast:BTC/USDT          → full forecast JSON
            forecast:BTC/USDT:ts       → generation timestamp
            forecast:latest_run        → last cycle timestamp
        """
        key          = f"{FORECAST_KEY_PREFIX}:{forecast.symbol}"
        forecast_data = forecast.to_dict()

        def _store():
            self.cache.client.setex(
                key, FORECAST_TTL, json.dumps(forecast_data)
            )
            self.cache.client.setex(
                f"{key}:ts", FORECAST_TTL, forecast.generated_at
            )
            self.cache.client.set(
                f"{FORECAST_KEY_PREFIX}:latest_run",
                forecast.generated_at,
            )

        await asyncio.to_thread(_store)

    async def generate_forecast(self, pair: str) -> Optional[Forecast]:
        """
        Full pipeline for one pair:
        get price → get signals → run meta-model → return forecast.
        """
        # Get current price
        price = await self._get_current_price(pair)
        if price is None:
            logger.warning(f"{pair}: No price available — skipping")
            return None

        # Get specialist signals
        signals = await self._get_specialist_signals(pair)
        if not signals:
            logger.warning(f"{pair}: No specialist signals — skipping")
            return None

        # Generate forecast
        forecast = self.meta_model.generate_forecast(
            signals=signals,
            current_price=price,
            symbol=pair,
        )

        return forecast

    async def run_cycle(self) -> None:
        """One forecast cycle for all pairs."""
        logger.info("═══ Forecast cycle starting ═══")

        for pair in TRADING_PAIRS:
            forecast = await self.generate_forecast(pair)

            if forecast is None:
                continue

            await self._store_forecast(forecast)

            # Log forecast
            action_icon = "🟢" if forecast.actionable else "⚪"
            logger.info(
                f"{pair:12s} │ {forecast.direction:10s} │ "
                f"conf={forecast.confidence:.3f} │ "
                f"target={forecast.forecast_price:>10.2f} │ "
                f"range=[{forecast.price_range[0]:.2f}, "
                f"{forecast.price_range[1]:.2f}] │ "
                f"{forecast.specialist_agreement} │ "
                f"{'ACTIONABLE' if forecast.actionable else 'hold'}"
            )

        logger.info("═══ Forecast cycle complete ═══")

    async def run_loop(self) -> None:
        """Continuous forecast loop."""
        logger.info(
            f"Starting live forecast loop — "
            f"interval={FORECAST_INTERVAL}s, "
            f"pairs={len(TRADING_PAIRS)}"
        )

        # Run first cycle immediately
        await self.run_cycle()

        while True:
            try:
                await asyncio.sleep(FORECAST_INTERVAL)
                await self.run_cycle()
            except asyncio.CancelledError:
                logger.info("Forecast loop cancelled")
                break

    async def stop(self) -> None:
        """Clean shutdown."""
        if self.cache:
            await self.cache.disconnect()
        logger.info("LiveForecastRunner stopped")


# ── Utility: read forecasts from Redis (for Trade Agent) ──────

async def get_forecast(
    cache: RedisCache, pair: str
) -> Optional[dict]:
    """
    Reads the latest forecast for a pair from Redis.
    Used by the Trade Agent (Sprint 4).
    """
    key = f"{FORECAST_KEY_PREFIX}:{pair}"

    def _get():
        data = cache.client.get(key)
        return json.loads(data) if data else None

    return await asyncio.to_thread(_get)


async def get_all_forecasts(cache: RedisCache) -> Dict[str, dict]:
    """Reads forecasts for all pairs from Redis."""
    forecasts = {}
    for pair in TRADING_PAIRS:
        fc = await get_forecast(cache, pair)
        if fc is not None:
            forecasts[pair] = fc
    return forecasts


# ── Test mode ─────────────────────────────────────────────────

async def run_once() -> None:
    """
    Single forecast cycle — generates, stores, and verifies.
    """
    runner = LiveForecastRunner()
    await runner.start()

    print(f"\n{'='*75}")
    print("  META-MODEL FORECAST TEST — Single Cycle")
    print(f"{'='*75}")

    for pair in TRADING_PAIRS:
        forecast = await runner.generate_forecast(pair)

        if forecast is None:
            print(f"\n  {pair}: ❌ No forecast (missing price or signals)")
            continue

        await runner._store_forecast(forecast)

        action_str = "✅ ACTIONABLE" if forecast.actionable else "⚪ Hold (below threshold)"

        print(f"\n  {pair}")
        print(f"    Direction:         {forecast.direction}")
        print(f"    Confidence:        {forecast.confidence:.4f}")
        print(f"    Current Price:     {forecast.current_price:.2f}")
        print(f"    Forecast Price:    {forecast.forecast_price:.2f}")
        print(f"    Price Range:       [{forecast.price_range[0]:.2f}, {forecast.price_range[1]:.2f}]")
        print(f"    Invalidation:      {forecast.invalidation_price:.2f}")
        print(f"    Time Horizon:      {forecast.time_horizon}")
        print(f"    Agreement:         {forecast.specialist_agreement}")
        print(f"    Specialists:       {', '.join(forecast.specialists_used)}")
        print(f"    Status:            {action_str}")

    # Verify Redis
    print(f"\n{'='*75}")
    print("  REDIS VERIFICATION")
    print(f"{'='*75}")

    forecasts = await get_all_forecasts(runner.cache)
    for pair, fc in forecasts.items():
        print(
            f"  {pair:12s} │ {fc['direction']:10s} │ "
            f"conf={fc['confidence']:.3f} │ "
            f"target={fc['forecast_price']:>10.2f} │ "
            f"{'ACTIONABLE' if fc['actionable'] else 'hold'} │ "
            f"stored {fc['generated_at'][:19]}"
        )

    # Show all forecast keys
    def _get_keys():
        return runner.cache.client.keys("forecast:*")

    keys = await asyncio.to_thread(_get_keys)
    print(f"\n  Forecast keys in Redis ({len(keys)}):")
    for k in sorted(keys):
        print(f"    {k}")

    # Show the full JSON for one pair as example
    if forecasts:
        example_pair = list(forecasts.keys())[0]
        print(f"\n{'='*75}")
        print(f"  EXAMPLE FORECAST JSON — {example_pair}")
        print(f"{'='*75}")
        print(json.dumps(forecasts[example_pair], indent=2))

    print(f"\n  Total forecasts: {len(forecasts)}/{len(TRADING_PAIRS)}")
    print("✅ Sprint 3 — Meta-Model forecast test complete")

    await runner.stop()


# ── Main ──────────────────────────────────────────────────────

async def main() -> None:
    """
    Sprint 3 — Live forecast generation.

    Run modes:
      --test    Single cycle, print results, exit
      (default) Continuous loop every 60 seconds
    """
    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if "--test" in sys.argv:
        await run_once()
        return

    runner = LiveForecastRunner()
    try:
        await runner.start()
        await runner.run_loop()
    except KeyboardInterrupt:
        logger.info("Shutdown requested (Ctrl+C)")
    finally:
        await runner.stop()


if __name__ == "__main__":
    asyncio.run(main())