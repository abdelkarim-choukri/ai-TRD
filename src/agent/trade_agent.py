"""
trade_agent.py — Agent Layer
Sprint 10: Per-trade agent with state machine upgrade.

Replaces Sprint 4's simple while-loop with explicit states:
  IDLE → EVALUATING → ENTERING → MONITORING ↔ ADJUSTING → EXITING

New capabilities:
  - State machine with validated transitions + journal
  - Dynamic SL/TP: trailing stops, breakeven lock, profit tightening
  - Pre-entry evaluation (multi-check before opening)
  - Every decision recorded with reasoning

Location: src/agent/trade_agent.py
"""

import logging
import asyncio
import json
from typing import Optional
from datetime import datetime, timezone, timedelta

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.agent.state_machine import (
    State, StateMachine, SLTPConfig, TradeJournal,
    compute_trailing_sl,
)
from src.agent.paper_trader import PaperTrader, Position, Side, TradeStatus
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

CHECK_INTERVAL   = 10
TIME_HORIZON_H   = 6
MIN_RISK_REWARD  = 1.5


class TradeAgent:
    """Per-trade agent with state machine lifecycle."""

    def __init__(self, symbol, side, entry_price, stop_loss, take_profit,
                 confidence, paper_trader, cache, forecast=None):
        self.symbol       = symbol
        self.side         = side
        self.entry_price  = entry_price
        self.stop_loss    = stop_loss
        self.take_profit  = take_profit
        self.confidence   = confidence
        self.paper_trader = paper_trader
        self.cache        = cache
        self.forecast     = forecast or {}
        self.position     = None
        self.trade_id     = None
        self.is_running   = False
        self.deadline     = None
        self.sm           = StateMachine(symbol)
        self.sltp         = None
        self.peak_price   = entry_price
        self.trough_price = entry_price
        self.check_count  = 0

    async def _get_current_price(self):
        def _get():
            data = self.cache.client.get(f"ticker:{self.symbol}")
            return json.loads(data) if data else None
        ticker = await asyncio.to_thread(_get)
        if ticker and "last" in ticker:
            return float(ticker["last"])
        def _get_signal():
            data = self.cache.client.get(f"signal:trend:{self.symbol}")
            return json.loads(data) if data else None
        signal = await asyncio.to_thread(_get_signal)
        if signal and "ema_21" in signal:
            return float(signal["ema_21"])
        return None

    async def _handle_evaluating(self):
        checks = {}
        if self.side == Side.LONG:
            reward = self.take_profit - self.entry_price
            risk   = self.entry_price - self.stop_loss
        else:
            reward = self.entry_price - self.take_profit
            risk   = self.stop_loss - self.entry_price
        rr = reward / risk if risk > 0 else 0
        checks["risk_reward"] = round(rr, 2)
        can_trade, reason = self.paper_trader.check_can_trade()
        checks["can_trade"] = can_trade
        current = await self._get_current_price()
        if current:
            slip = abs(current - self.entry_price) / self.entry_price
            checks["slippage"] = round(slip, 4)
            slip_ok = slip < 0.005
        else:
            slip_ok = True
        all_pass = rr >= MIN_RISK_REWARD and can_trade and slip_ok and self.confidence >= 0.70
        if all_pass:
            self.sm.transition(State.ENTERING, "checks_passed", f"R:R={rr:.1f}", checks)
            return State.ENTERING
        else:
            self.sm.transition(State.IDLE, "checks_failed", f"R:R={rr:.1f}", checks)
            return State.IDLE

    async def _handle_entering(self):
        self.position = await self.paper_trader.open_trade(
            self.symbol, self.side, self.entry_price,
            self.stop_loss, self.take_profit, self.confidence,
        )
        if not self.position:
            self.sm.transition(State.IDLE, "open_failed", "PaperTrader rejected")
            return State.IDLE
        self.trade_id = self.position.trade_id
        self.sm.journal.trade_id = self.trade_id
        self.deadline = datetime.now(timezone.utc) + timedelta(hours=TIME_HORIZON_H)
        self.sltp = SLTPConfig(
            initial_sl=self.stop_loss, initial_tp=self.take_profit,
            current_sl=self.stop_loss, current_tp=self.take_profit,
        )
        self.sm.transition(State.MONITORING, "position_opened",
            f"{self.side.value} @ {self.entry_price:.2f}",
            {"trade_id": self.trade_id, "value": self.position.position_value})
        return State.MONITORING

    async def _handle_monitoring(self, price):
        self.check_count += 1
        if self.side == Side.LONG:
            self.peak_price = max(self.peak_price, price)
        else:
            self.trough_price = min(self.trough_price, price)
        self.position = await self.paper_trader.update_position(self.trade_id, price)
        if not self.position:
            return State.EXITING
        sl = self.sltp.current_sl if self.sltp else self.stop_loss
        tp = self.sltp.current_tp if self.sltp else self.take_profit
        # Stop loss
        if (self.side == Side.LONG and price <= sl) or (self.side == Side.SHORT and price >= sl):
            self.sm.transition(State.EXITING, "stop_loss_hit",
                f"price={price:.2f} vs SL={sl:.2f}", {"price": price, "pnl": self.position.pnl})
            return State.EXITING
        # Take profit
        if (self.side == Side.LONG and price >= tp) or (self.side == Side.SHORT and price <= tp):
            self.sm.transition(State.EXITING, "take_profit_hit",
                f"price={price:.2f} vs TP={tp:.2f}", {"price": price, "pnl": self.position.pnl})
            return State.EXITING
        # Timeout
        if self.deadline and datetime.now(timezone.utc) >= self.deadline:
            self.sm.transition(State.EXITING, "timeout",
                f"{TIME_HORIZON_H}h expired", {"price": price, "pnl": self.position.pnl})
            return State.EXITING
        # Trailing stop
        if self.sltp and self.sltp.trailing_enabled:
            old_sl = self.sltp.current_sl
            self.sltp = compute_trailing_sl(self.sltp, self.entry_price, price, self.side.value)
            if self.sltp.current_sl != old_sl:
                self.sm.transition(State.ADJUSTING, "trailing_stop",
                    f"SL: {old_sl:.2f} → {self.sltp.current_sl:.2f}", {"price": price})
                return State.ADJUSTING
        return State.MONITORING

    async def _handle_adjusting(self):
        self.sm.transition(State.MONITORING, "adjustment_applied",
            f"SL={self.sltp.current_sl:.2f}")
        return State.MONITORING

    async def _handle_exiting(self, price):
        reason = "unknown"
        for e in reversed(self.sm.journal.entries):
            if e.state_to == State.EXITING.value:
                reason = e.event
                break
        closed = await self.paper_trader.close_trade(self.trade_id, price, reason)
        if closed:
            return ("win" if closed.pnl > 0 else "loss" if closed.pnl < 0 else "breakeven"), closed.pnl
        return "close_failed", 0.0

    async def run(self):
        self.is_running = True
        self.sm.transition(State.EVALUATING, "forecast_received",
            f"{self.side.value} {self.symbol} conf={self.confidence:.2f}",
            {"direction": self.side.value, "confidence": self.confidence})

        next_s = await self._handle_evaluating()
        if next_s == State.IDLE:
            return self.sm.finish("rejected")

        next_s = await self._handle_entering()
        if next_s == State.IDLE:
            return self.sm.finish("rejected")

        while self.is_running and self.sm.is_in(State.MONITORING):
            try:
                await asyncio.sleep(CHECK_INTERVAL)
                price = await self._get_current_price()
                if not price:
                    continue
                next_s = await self._handle_monitoring(price)
                if next_s == State.ADJUSTING:
                    await self._handle_adjusting()
                elif next_s == State.EXITING:
                    break
            except asyncio.CancelledError:
                self.sm.transition(State.EXITING, "cancelled", "External cancel")
                break

        self.is_running = False
        price = await self._get_current_price()
        if not price and self.position:
            price = self.position.current_price
        if price and self.trade_id:
            outcome, pnl = await self._handle_exiting(price)
        else:
            outcome, pnl = "close_failed", 0.0

        journal = self.sm.finish(outcome, pnl)
        await self._save_journal(journal)
        logger.info(f"[{self.symbol}] Complete: {journal.summary()}")
        return journal

    async def _save_journal(self, journal):
        key = f"journal:{self.symbol}:{self.trade_id or 'no_trade'}"
        def _store():
            self.cache.client.setex(key, 86400*7, json.dumps(journal.to_dict()))
            self.cache.client.rpush("journal:history", json.dumps(journal.to_dict()))
            self.cache.client.expire("journal:history", 86400*7)
        await asyncio.to_thread(_store)

    async def cancel(self):
        self.is_running = False


def create_agent_from_forecast(forecast, paper_trader, cache):
    if not forecast.get("actionable"):
        return None
    direction = forecast.get("direction", "sideways")
    if direction == "sideways":
        return None
    symbol = forecast["symbol"]
    cp = forecast["current_price"]
    fp = forecast["forecast_price"]
    inv = forecast["invalidation_price"]
    conf = forecast.get("confidence", 0.0)
    if direction == "uptrend":
        side, sl, tp = Side.LONG, inv, fp
    elif direction == "downtrend":
        side, sl, tp = Side.SHORT, inv, fp
    else:
        return None
    if side == Side.LONG and (sl >= cp or tp <= cp):
        return None
    if side == Side.SHORT and (sl <= cp or tp >= cp):
        return None
    return TradeAgent(symbol, side, cp, sl, tp, conf, paper_trader, cache, forecast)