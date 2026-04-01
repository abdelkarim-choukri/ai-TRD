"""
live_agent.py — Agent Layer
Sprint 10: Live agent runner with cooldown and journaling.

Upgrades from Sprint 4:
  - Cooldown after losses (no revenge trading)
  - Journal collection from completed trades
  - Portfolio health monitoring with daily summary
  - Graceful shutdown with trade preservation

Location: src/agent/live_agent.py
"""

import logging
import asyncio
import json
import sys
import os
from typing import Dict, Optional, Set

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.agent.trade_agent import TradeAgent, create_agent_from_forecast
from src.agent.paper_trader import PaperTrader, Side
from src.agent.state_machine import CooldownTracker, TradeJournal
from src.models.live_forecast import get_all_forecasts, TRADING_PAIRS
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

SCAN_INTERVAL = 30


class LiveAgentRunner:
    """
    Main agent loop with cooldown tracking and journaling.

    Flow per scan:
      1. Clean up completed agents
      2. Check cooldowns
      3. Read actionable forecasts
      4. Spawn trade agents for new signals
      5. Log portfolio status
    """

    def __init__(self):
        self.cache          = None
        self.paper_trader   = PaperTrader()
        self.active_tasks:  Dict[str, asyncio.Task] = {}
        self.active_symbols: Set[str] = set()
        self.cooldown       = CooldownTracker()
        self.journals:      list = []

    async def start(self):
        self.cache = RedisCache()
        await self.cache.connect()
        await self.paper_trader.start(self.cache)
        await self._load_cooldowns()
        logger.info("LiveAgentRunner v2 started")

    async def _load_cooldowns(self):
        def _get():
            data = self.cache.client.get("agent:cooldowns")
            return json.loads(data) if data else None
        state = await asyncio.to_thread(_get)
        if state:
            self.cooldown.cooldowns = state.get("cooldowns", {})
            self.cooldown.consecutive_losses = state.get("consecutive_losses", {})

    async def _save_cooldowns(self):
        def _set():
            self.cache.client.setex(
                "agent:cooldowns", 86400 * 7,
                json.dumps(self.cooldown.to_dict()),
            )
        await asyncio.to_thread(_set)

    async def _scan_forecasts(self):
        forecasts = await get_all_forecasts(self.cache)

        for pair, forecast in forecasts.items():
            if not forecast.get("actionable"):
                continue
            if forecast.get("direction") == "sideways":
                continue
            if pair in self.active_symbols:
                continue

            # Cooldown check
            if self.cooldown.is_cooling(pair):
                remaining = self.cooldown.get_remaining(pair)
                logger.info(f"{pair}: In cooldown ({remaining:.0f}min remaining)")
                continue

            can_trade, reason = self.paper_trader.check_can_trade()
            if not can_trade:
                logger.warning(f"Cannot trade: {reason}")
                break

            agent = create_agent_from_forecast(
                forecast, self.paper_trader, self.cache
            )
            if agent is None:
                continue

            task = asyncio.create_task(
                self._run_agent(agent, pair),
                name=f"agent_{pair}",
            )
            self.active_tasks[pair] = task
            self.active_symbols.add(pair)
            logger.info(f"{pair}: Trade agent spawned — {forecast['direction']}")

    async def _run_agent(self, agent: TradeAgent, symbol: str):
        try:
            journal = await agent.run()

            if journal:
                self.journals.append(journal)

                if journal.outcome == "loss":
                    count = self.cooldown.record_loss(symbol)
                    self.cooldown.start_cooldown(symbol, count)
                    await self._save_cooldowns()
                elif journal.outcome == "win":
                    self.cooldown.record_win(symbol)
                    await self._save_cooldowns()

                logger.info(f"{symbol}: {journal.summary()}")

        except Exception as e:
            logger.error(f"{symbol}: Agent error — {e}")
        finally:
            self.active_symbols.discard(symbol)
            self.active_tasks.pop(symbol, None)

    async def _cleanup_completed(self):
        done = [s for s, t in self.active_tasks.items() if t.done()]
        for s in done:
            self.active_tasks.pop(s, None)
            self.active_symbols.discard(s)

    async def run_loop(self):
        logger.info(f"Starting agent loop — interval={SCAN_INTERVAL}s")

        while True:
            try:
                await self._cleanup_completed()
                await self._scan_forecasts()

                summary = self.paper_trader.get_portfolio_summary()
                logger.info(
                    f"Portfolio: ${summary['balance']:.2f} | "
                    f"P&L: ${summary['total_pnl']:+.2f} | "
                    f"Trades: {summary['total_trades']} | "
                    f"Win: {summary['win_rate']:.0%} | "
                    f"Open: {summary['open_count']} | "
                    f"Cooldowns: {len(self.cooldown.cooldowns)}"
                )

                await asyncio.sleep(SCAN_INTERVAL)

            except asyncio.CancelledError:
                break

    async def stop(self):
        for sym, task in self.active_tasks.items():
            task.cancel()
        if self.active_tasks:
            await asyncio.gather(*self.active_tasks.values(), return_exceptions=True)
        if self.cache:
            await self.cache.disconnect()
        logger.info("LiveAgentRunner stopped")


# ── Test mode ─────────────────────────────────────────────────

async def run_test():
    runner = LiveAgentRunner()
    await runner.start()
    await runner.paper_trader.reset()

    print(f"\n{'='*70}")
    print("  SPRINT 10 — TRADE AGENT STATE MACHINE TEST")
    print(f"{'='*70}")

    summary = runner.paper_trader.get_portfolio_summary()
    print(f"\n  Starting balance: ${summary['balance']:.2f}")

    # Read forecasts
    print(f"\n{'─'*70}")
    print("  Step 1: Reading forecasts")
    print(f"{'─'*70}")

    forecasts = await get_all_forecasts(runner.cache)
    if not forecasts:
        print("  ❌ No forecasts. Run live_signal --test + live_forecast --test first")
        await runner.stop()
        return

    for pair, fc in forecasts.items():
        status = "✅ ACTIONABLE" if fc["actionable"] else "⚪ Hold"
        print(f"  {pair:12s} │ {fc['direction']:10s} │ conf={fc['confidence']:.3f} │ {status}")

    # Simulate actionable forecast
    print(f"\n{'─'*70}")
    print("  Step 2: Simulating trade with state machine")
    print(f"{'─'*70}")

    btc = forecasts.get("BTC/USDT")
    price = btc["current_price"] if btc else 66800.0

    sim = {
        "symbol": "BTC/USDT",
        "forecast_price": round(price * 1.015, 2),
        "current_price": price,
        "direction": "uptrend",
        "confidence": 0.78,
        "invalidation_price": round(price * 0.97, 2),
        "actionable": True,
    }

    agent = create_agent_from_forecast(sim, runner.paper_trader, runner.cache)
    if not agent:
        print("  ❌ Could not create agent")
        await runner.stop()
        return

    print(f"  Agent created: {agent.side.value} {agent.symbol}")
    print(f"  Entry: ${price:.2f} | SL: ${sim['invalidation_price']:.2f} | TP: ${sim['forecast_price']:.2f}")

    # Open trade manually (don't run monitor loop)
    pos = await runner.paper_trader.open_trade(
        agent.symbol, agent.side, agent.entry_price,
        agent.stop_loss, agent.take_profit, agent.confidence,
    )

    if not pos:
        print("  ❌ Trade rejected")
        await runner.stop()
        return

    print(f"  ✅ Opened: ID={pos.trade_id} val=${pos.position_value:.2f}")

    # Simulate trailing stop
    print(f"\n{'─'*70}")
    print("  Step 3: Trailing stop simulation")
    print(f"{'─'*70}")

    from src.agent.state_machine import SLTPConfig, compute_trailing_sl

    sltp = SLTPConfig(
        initial_sl=agent.stop_loss, initial_tp=agent.take_profit,
        current_sl=agent.stop_loss, current_tp=agent.take_profit,
    )

    moves = [1.003, 1.006, 1.010, 1.015, 1.012]
    for mult in moves:
        sim_price = round(price * mult, 2)
        old_sl = sltp.current_sl
        sltp = compute_trailing_sl(sltp, price, sim_price, "long")
        moved = "→ SL moved" if sltp.current_sl != old_sl else "  SL unchanged"
        pnl_pct = (sim_price - price) / price * 100
        print(f"  ${sim_price:.2f} ({pnl_pct:+.1f}%) | SL={sltp.current_sl:.2f} | BE={'✓' if sltp.at_breakeven else '✗'} | {moved}")

    print(f"\n  Adjustments made: {sltp.n_adjustments}")
    print(f"  Breakeven locked: {sltp.at_breakeven}")

    # Close trade
    print(f"\n{'─'*70}")
    print("  Step 4: Closing trade")
    print(f"{'─'*70}")

    close_price = round(price * 1.012, 2)
    closed = await runner.paper_trader.close_trade(pos.trade_id, close_price, "take_profit")
    print(f"  ✅ Closed @ ${close_price:.2f} | P&L: ${closed.pnl:+.2f} ({closed.pnl_pct:+.2%})")

    # Cooldown test
    print(f"\n{'─'*70}")
    print("  Step 5: Cooldown system")
    print(f"{'─'*70}")

    runner.cooldown.record_loss("TEST/USDT")
    runner.cooldown.start_cooldown("TEST/USDT", 1)
    print(f"  TEST/USDT: cooling={runner.cooldown.is_cooling('TEST/USDT')}")
    print(f"  TEST/USDT: remaining={runner.cooldown.get_remaining('TEST/USDT'):.0f}min")
    print(f"  BTC/USDT: cooling={runner.cooldown.is_cooling('BTC/USDT')}")

    runner.cooldown.record_loss("TEST/USDT")
    runner.cooldown.start_cooldown("TEST/USDT", 2)
    print(f"  TEST/USDT after 2nd loss: remaining={runner.cooldown.get_remaining('TEST/USDT'):.0f}min (doubled)")

    # Portfolio summary
    print(f"\n{'─'*70}")
    print("  Step 6: Portfolio summary")
    print(f"{'─'*70}")

    summary = runner.paper_trader.get_portfolio_summary()
    print(f"  Balance:  ${summary['balance']:.2f}")
    print(f"  P&L:      ${summary['total_pnl']:+.2f}")
    print(f"  Trades:   {summary['total_trades']}")
    print(f"  Win Rate: {summary['win_rate']:.0%}")

    print(f"\n{'='*70}")
    print("  ✅ Sprint 10 — Trade Agent State Machine test complete")
    print(f"{'='*70}\n")

    await runner.stop()


async def main():
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")

    if "--test" in sys.argv:
        await run_test()
        return

    runner = LiveAgentRunner()
    try:
        await runner.start()
        await runner.run_loop()
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
    finally:
        await runner.stop()

if __name__ == "__main__":
    asyncio.run(main())