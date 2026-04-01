"""
test_sprint4.py — Tests
Sprint 4 end-to-end validation for Trade Agent + Paper Trader.

Tests:
  1. PaperTrader unit tests — open, update, close, P&L math
  2. Risk checks — max concurrent, daily loss cap, min balance
  3. TradeAgent factory — create from forecast, direction logic
  4. SL/TP logic — stop loss and take profit detection
  5. Portfolio tracking — balance, win rate, trade history
  6. Redis persistence — state survives save/load cycle
  7. Integration — full pipeline: forecast → agent → trade → close

Usage:
    cd ~/crypto-trading-ai
    python -m tests.agent.test_sprint4

Prerequisites:
    - Redis must be running
    - Forecasts should be in Redis (run live_forecast --test first)
"""

import logging
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.agent.paper_trader import (
    PaperTrader, Position, Portfolio, Side, TradeStatus,
    STARTING_BALANCE, MAX_CONCURRENT, MAX_POSITION_SIZE,
)
from src.agent.trade_agent import TradeAgent, create_agent_from_forecast
from src.models.live_forecast import get_all_forecasts, TRADING_PAIRS
from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        msg = f"  ❌ {name}"
        if detail:
            msg += f" — {detail}"
        print(msg)


async def test_paper_trader_basics(cache: RedisCache) -> None:
    """Test 1: PaperTrader open, update, close, P&L."""
    print(f"\n{'─'*60}")
    print("  TEST 1: PaperTrader basics")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    # Check starting state
    check("Starting balance is $10,000", pt.portfolio.balance == STARTING_BALANCE)
    check("No open positions", len(pt.portfolio.open_positions) == 0)
    check("Zero total trades", pt.portfolio.total_trades == 0)

    # Open a LONG trade
    pos = await pt.open_trade(
        symbol="BTC/USDT", side=Side.LONG,
        price=66000.0, stop_loss=64000.0, take_profit=68000.0,
        confidence=0.80,
    )
    check("Trade opened successfully", pos is not None)
    check("Position is OPEN", pos.status == TradeStatus.OPEN)
    check("Side is LONG", pos.side == Side.LONG)
    check("Entry price is 66000", pos.entry_price == 66000.0)
    check("P&L starts at 0", pos.pnl == 0.0)

    expected_value = STARTING_BALANCE * MAX_POSITION_SIZE  # $200
    check(
        f"Position value = ${expected_value:.0f} (2% of ${STARTING_BALANCE:.0f})",
        pos.position_value == expected_value,
    )
    check(
        f"Balance reduced by position value",
        pt.portfolio.balance == STARTING_BALANCE - expected_value,
    )

    # Update with higher price → positive P&L
    updated = await pt.update_position(pos.trade_id, 67000.0)
    check("Update returns position", updated is not None)
    check("Current price updated", updated.current_price == 67000.0)
    check("P&L is positive (price up on LONG)", updated.pnl > 0)

    expected_pnl = (67000.0 - 66000.0) * pos.quantity
    check(
        f"P&L math correct (${expected_pnl:.2f})",
        abs(updated.pnl - expected_pnl) < 0.01,
    )

    # Update with lower price → negative P&L
    updated2 = await pt.update_position(pos.trade_id, 65000.0)
    check("P&L is negative (price down on LONG)", updated2.pnl < 0)

    # Close the trade
    closed = await pt.close_trade(pos.trade_id, 67500.0, "take_profit")
    check("Trade closed successfully", closed is not None)
    check("Status is CLOSED", closed.status == TradeStatus.CLOSED)
    check("Close reason is take_profit", closed.close_reason == "take_profit")
    check("Realized P&L is positive", closed.pnl > 0)
    check("closed_at is set", closed.closed_at is not None)

    # Portfolio updated
    check("Total trades incremented to 1", pt.portfolio.total_trades == 1)
    check("Winning trades is 1", pt.portfolio.winning_trades == 1)
    check("Balance restored + P&L", pt.portfolio.balance > STARTING_BALANCE)
    check("No open positions after close", len(pt.portfolio.open_positions) == 0)

    await pt.reset()


async def test_short_trade(cache: RedisCache) -> None:
    """Test 2: SHORT trade P&L logic."""
    print(f"\n{'─'*60}")
    print("  TEST 2: SHORT trade P&L")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    pos = await pt.open_trade(
        symbol="ETH/USDT", side=Side.SHORT,
        price=2000.0, stop_loss=2100.0, take_profit=1900.0,
        confidence=0.75,
    )
    check("SHORT trade opened", pos is not None)
    check("Side is SHORT", pos.side == Side.SHORT)

    # Price goes down → profit for short
    updated = await pt.update_position(pos.trade_id, 1950.0)
    check("SHORT profit when price drops", updated.pnl > 0)

    # Price goes up → loss for short
    updated2 = await pt.update_position(pos.trade_id, 2050.0)
    check("SHORT loss when price rises", updated2.pnl < 0)

    # Close at profit
    closed = await pt.close_trade(pos.trade_id, 1920.0, "take_profit")
    check("SHORT close P&L is positive", closed.pnl > 0)
    check("Portfolio has profit", pt.portfolio.total_pnl > 0)

    await pt.reset()


async def test_risk_checks(cache: RedisCache) -> None:
    """Test 3: Risk limits — max concurrent, daily loss, min balance."""
    print(f"\n{'─'*60}")
    print("  TEST 3: Risk checks")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    # Should be able to trade initially
    can, reason = pt.check_can_trade()
    check("Can trade initially", can)

    # Open MAX_CONCURRENT trades
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    for i, sym in enumerate(symbols[:MAX_CONCURRENT]):
        pos = await pt.open_trade(
            symbol=sym, side=Side.LONG,
            price=1000.0 * (i + 1), stop_loss=900.0 * (i + 1),
            take_profit=1100.0 * (i + 1),
        )
        check(f"Trade {i+1} opened ({sym})", pos is not None)

    # Now should be at max
    can, reason = pt.check_can_trade()
    check("Cannot trade at max concurrent", not can)
    check("Reason mentions max concurrent", "Max concurrent" in reason)

    # Close one → should be able to trade again
    first_id = list(pt.portfolio.open_positions.keys())[0]
    await pt.close_trade(first_id, 1050.0, "take_profit")
    can, reason = pt.check_can_trade()
    check("Can trade after closing one", can)

    # Test duplicate symbol rejection
    pos_dup = await pt.open_trade(
        symbol="ETH/USDT", side=Side.LONG,
        price=2000.0, stop_loss=1900.0, take_profit=2100.0,
    )
    check("Duplicate symbol rejected", pos_dup is None)

    # Test daily loss cap
    await pt.reset()
    pt.portfolio.daily_pnl = -(STARTING_BALANCE * 0.06)  # -6% (exceeds 5%)
    pt.portfolio.daily_date = ""  # force reset check to use current date
    pt._reset_daily_pnl()
    # After reset, daily_pnl should be 0 (new day)
    # So let's set it after reset
    pt.portfolio.daily_pnl = -(STARTING_BALANCE * 0.06)
    can, reason = pt.check_can_trade()
    check("Daily loss cap blocks trading", not can)
    check("Reason mentions daily loss", "Daily loss" in reason)

    await pt.reset()


async def test_agent_factory(cache: RedisCache) -> None:
    """Test 4: create_agent_from_forecast logic."""
    print(f"\n{'─'*60}")
    print("  TEST 4: TradeAgent factory")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    # Actionable uptrend
    forecast_up = {
        "symbol": "BTC/USDT",
        "forecast_price": 68000.0,
        "current_price": 66000.0,
        "direction": "uptrend",
        "confidence": 0.80,
        "invalidation_price": 64000.0,
        "actionable": True,
    }
    agent = create_agent_from_forecast(forecast_up, pt, cache)
    check("Agent created for uptrend", agent is not None)
    check("Agent side is LONG", agent.side == Side.LONG)
    check("SL = invalidation (64000)", agent.stop_loss == 64000.0)
    check("TP = forecast price (68000)", agent.take_profit == 68000.0)

    # Actionable downtrend
    forecast_down = {
        "symbol": "ETH/USDT",
        "forecast_price": 1800.0,
        "current_price": 2000.0,
        "direction": "downtrend",
        "confidence": 0.75,
        "invalidation_price": 2200.0,
        "actionable": True,
    }
    agent_down = create_agent_from_forecast(forecast_down, pt, cache)
    check("Agent created for downtrend", agent_down is not None)
    check("Agent side is SHORT", agent_down.side == Side.SHORT)
    check("SL = invalidation (2200)", agent_down.stop_loss == 2200.0)
    check("TP = forecast price (1800)", agent_down.take_profit == 1800.0)

    # Not actionable → no agent
    forecast_hold = {**forecast_up, "actionable": False}
    agent_hold = create_agent_from_forecast(forecast_hold, pt, cache)
    check("No agent for non-actionable", agent_hold is None)

    # Sideways → no agent
    forecast_side = {**forecast_up, "direction": "sideways"}
    agent_side = create_agent_from_forecast(forecast_side, pt, cache)
    check("No agent for sideways", agent_side is None)

    await pt.reset()


async def test_sl_tp_logic(cache: RedisCache) -> None:
    """Test 5: Stop loss and take profit detection."""
    print(f"\n{'─'*60}")
    print("  TEST 5: SL/TP detection logic")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)

    # LONG SL/TP
    agent_long = TradeAgent(
        symbol="BTC/USDT", side=Side.LONG,
        entry_price=66000.0, stop_loss=64000.0, take_profit=68000.0,
        confidence=0.80, paper_trader=pt, cache=cache,
    )

    check("LONG: SL not hit at 65000", not agent_long._check_stop_loss(65000.0))
    check("LONG: SL hit at 64000", agent_long._check_stop_loss(64000.0))
    check("LONG: SL hit at 63000", agent_long._check_stop_loss(63000.0))
    check("LONG: TP not hit at 67000", not agent_long._check_take_profit(67000.0))
    check("LONG: TP hit at 68000", agent_long._check_take_profit(68000.0))
    check("LONG: TP hit at 69000", agent_long._check_take_profit(69000.0))

    # SHORT SL/TP
    agent_short = TradeAgent(
        symbol="ETH/USDT", side=Side.SHORT,
        entry_price=2000.0, stop_loss=2200.0, take_profit=1800.0,
        confidence=0.75, paper_trader=pt, cache=cache,
    )

    check("SHORT: SL not hit at 2100", not agent_short._check_stop_loss(2100.0))
    check("SHORT: SL hit at 2200", agent_short._check_stop_loss(2200.0))
    check("SHORT: SL hit at 2300", agent_short._check_stop_loss(2300.0))
    check("SHORT: TP not hit at 1900", not agent_short._check_take_profit(1900.0))
    check("SHORT: TP hit at 1800", agent_short._check_take_profit(1800.0))
    check("SHORT: TP hit at 1700", agent_short._check_take_profit(1700.0))

    await pt.reset()


async def test_portfolio_tracking(cache: RedisCache) -> None:
    """Test 6: Portfolio stats after multiple trades."""
    print(f"\n{'─'*60}")
    print("  TEST 6: Portfolio tracking")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    # Trade 1: Winner (+$5)
    pos1 = await pt.open_trade(
        symbol="BTC/USDT", side=Side.LONG,
        price=66000.0, stop_loss=64000.0, take_profit=68000.0,
    )
    await pt.close_trade(pos1.trade_id, 67650.0, "take_profit")

    # Trade 2: Loser (-$3)
    pos2 = await pt.open_trade(
        symbol="ETH/USDT", side=Side.LONG,
        price=2000.0, stop_loss=1900.0, take_profit=2100.0,
    )
    await pt.close_trade(pos2.trade_id, 1970.0, "stop_loss")

    # Trade 3: Winner (+$2)
    pos3 = await pt.open_trade(
        symbol="SOL/USDT", side=Side.SHORT,
        price=80.0, stop_loss=85.0, take_profit=75.0,
    )
    await pt.close_trade(pos3.trade_id, 72.0, "take_profit")

    summary = pt.get_portfolio_summary()

    check("Total trades = 3", summary["total_trades"] == 3)
    check("Winning trades = 2", summary["winning_trades"] == 2)
    check("Losing trades = 1", summary["losing_trades"] == 1)
    check("Win rate ~ 0.67", abs(summary["win_rate"] - 0.6667) < 0.01)
    check("No open positions", summary["open_count"] == 0)
    check("Total P&L tracked", summary["total_pnl"] != 0)
    check("Balance reflects trades", summary["balance"] != STARTING_BALANCE)

    await pt.reset()


async def test_redis_persistence(cache: RedisCache) -> None:
    """Test 7: State persists across save/load."""
    print(f"\n{'─'*60}")
    print("  TEST 7: Redis persistence")
    print(f"{'─'*60}")

    pt1 = PaperTrader()
    await pt1.start(cache)
    await pt1.reset()

    # Open a trade and save
    pos = await pt1.open_trade(
        symbol="BTC/USDT", side=Side.LONG,
        price=66000.0, stop_loss=64000.0, take_profit=68000.0,
    )
    balance_after = pt1.portfolio.balance

    # Create new PaperTrader and load state
    pt2 = PaperTrader()
    await pt2.start(cache)  # should load from Redis

    check("Balance persisted", abs(pt2.portfolio.balance - balance_after) < 0.01)
    check("Open position persisted", len(pt2.portfolio.open_positions) == 1)

    if pt2.portfolio.open_positions:
        loaded_pos = list(pt2.portfolio.open_positions.values())[0]
        check("Position symbol matches", loaded_pos.symbol == "BTC/USDT")
        check("Position entry price matches", loaded_pos.entry_price == 66000.0)

    # Clean up
    await pt1.reset()


async def test_integration(cache: RedisCache) -> None:
    """Test 8: Full pipeline forecast → agent → trade."""
    print(f"\n{'─'*60}")
    print("  TEST 8: Integration (forecast → agent → trade → close)")
    print(f"{'─'*60}")

    pt = PaperTrader()
    await pt.start(cache)
    await pt.reset()

    # Simulate a full actionable forecast
    forecast = {
        "symbol":             "BTC/USDT",
        "forecast_price":     68000.0,
        "current_price":      66000.0,
        "direction":          "uptrend",
        "confidence":         0.82,
        "invalidation_price": 64000.0,
        "actionable":         True,
    }

    # Create agent from forecast
    agent = create_agent_from_forecast(forecast, pt, cache)
    check("Agent created from forecast", agent is not None)

    # Open trade
    pos = await pt.open_trade(
        symbol=agent.symbol, side=agent.side,
        price=agent.entry_price, stop_loss=agent.stop_loss,
        take_profit=agent.take_profit, confidence=agent.confidence,
    )
    check("Trade opened from agent", pos is not None)

    # Simulate price movement and close
    await pt.update_position(pos.trade_id, 67000.0)
    closed = await pt.close_trade(pos.trade_id, 67500.0, "take_profit")

    check("Trade closed with P&L", closed is not None)
    check("P&L is positive", closed.pnl > 0)
    check("Close reason recorded", closed.close_reason == "take_profit")

    # Verify portfolio
    summary = pt.get_portfolio_summary()
    check("Portfolio balance updated", summary["balance"] > STARTING_BALANCE)
    check("Trade counted", summary["total_trades"] == 1)
    check("Win counted", summary["winning_trades"] == 1)

    await pt.reset()


async def main() -> None:
    global passed, failed

    logging.basicConfig(
        level="WARNING",
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    print(f"\n{'='*60}")
    print("  SPRINT 4 — TRADE AGENT END-TO-END TEST")
    print(f"{'='*60}")

    cache = RedisCache()
    await cache.connect()

    try:
        await test_paper_trader_basics(cache)
        await test_short_trade(cache)
        await test_risk_checks(cache)
        await test_agent_factory(cache)
        await test_sl_tp_logic(cache)
        await test_portfolio_tracking(cache)
        await test_redis_persistence(cache)
        await test_integration(cache)
    finally:
        # Final cleanup
        pt = PaperTrader()
        await pt.start(cache)
        await pt.reset()
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 4 complete — Trade Agent fully validated")
        print("   Next: Phase 2 — Specialist model expansion")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review output above")

    print()


if __name__ == "__main__":
    asyncio.run(main())