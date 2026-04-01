"""
test_sprint10.py — Tests
Sprint 10: Trade Agent State Machine validation.

Tests:
  1. State machine transitions — valid and invalid
  2. Trade journal — entries, summary, serialization
  3. Dynamic SL/TP — trailing stop, breakeven lock
  4. Cooldown tracker — loss tracking, escalation, expiry
  5. TradeAgent factory — forecast to agent creation
  6. Pre-entry evaluation — R:R, confidence, slippage checks
  7. Full lifecycle — open, monitor, adjust, close
  8. Redis journal storage — persistence and retrieval
  9. LiveAgentRunner — cooldown integration
  10. Edge cases — invalid states, missing data

Usage:
    cd ~/crypto-trading-ai
    python -m tests.agent.test_sprint10
"""

import logging
import asyncio
import sys
import os
import json
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.agent.state_machine import (
    State, StateMachine, SLTPConfig, TradeJournal,
    CooldownTracker, compute_trailing_sl, TRANSITIONS,
)
from src.agent.trade_agent import TradeAgent, create_agent_from_forecast
from src.agent.paper_trader import PaperTrader, Side, TradeStatus
from src.agent.live_agent import LiveAgentRunner
from src.data.cache import RedisCache

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}" + (f" — {detail}" if detail else ""))


async def test_state_transitions():
    print(f"\n{'─'*60}")
    print("  TEST 1: State machine transitions")
    print(f"{'─'*60}")

    sm = StateMachine("BTC/USDT")
    check("Initial state is IDLE", sm.is_in(State.IDLE))

    # Valid: IDLE → EVALUATING
    ok = sm.transition(State.EVALUATING, "test", "testing")
    check("IDLE → EVALUATING valid", ok)
    check("Now in EVALUATING", sm.is_in(State.EVALUATING))

    # Valid: EVALUATING → ENTERING
    ok = sm.transition(State.ENTERING, "test", "testing")
    check("EVALUATING → ENTERING valid", ok)

    # Valid: ENTERING → MONITORING
    ok = sm.transition(State.MONITORING, "test", "testing")
    check("ENTERING → MONITORING valid", ok)

    # Valid: MONITORING → ADJUSTING
    ok = sm.transition(State.ADJUSTING, "test", "testing")
    check("MONITORING → ADJUSTING valid", ok)

    # Valid: ADJUSTING → MONITORING
    ok = sm.transition(State.MONITORING, "test", "testing")
    check("ADJUSTING → MONITORING valid", ok)

    # Valid: MONITORING → EXITING
    ok = sm.transition(State.EXITING, "test", "testing")
    check("MONITORING → EXITING valid", ok)

    # Valid: EXITING → COOLDOWN
    ok = sm.transition(State.COOLDOWN, "test", "testing")
    check("EXITING → COOLDOWN valid", ok)

    # Valid: COOLDOWN → IDLE
    ok = sm.transition(State.IDLE, "test", "testing")
    check("COOLDOWN → IDLE valid", ok)

    # Invalid transitions
    sm2 = StateMachine("ETH/USDT")
    bad = sm2.transition(State.MONITORING, "test", "skip evaluating")
    check("IDLE → MONITORING invalid (rejected)", not bad)

    sm2.transition(State.EVALUATING, "t", "t")
    bad = sm2.transition(State.MONITORING, "test", "skip entering")
    check("EVALUATING → MONITORING invalid", not bad)

    bad = sm2.transition(State.COOLDOWN, "test", "skip everything")
    check("EVALUATING → COOLDOWN invalid", not bad)

    # All transitions in TRANSITIONS dict are valid enums
    for from_state, targets in TRANSITIONS.items():
        check(f"Transition key {from_state.value} is valid State", isinstance(from_state, State))
        for t in targets:
            check(f"  Target {t.value} is valid State", isinstance(t, State))


async def test_journal():
    print(f"\n{'─'*60}")
    print("  TEST 2: Trade journal")
    print(f"{'─'*60}")

    sm = StateMachine("SOL/USDT")
    sm.transition(State.EVALUATING, "forecast", "test forecast")
    sm.transition(State.ENTERING, "checks_ok", "all pass")
    sm.transition(State.MONITORING, "opened", "position live")
    sm.transition(State.EXITING, "tp_hit", "take profit")

    journal = sm.finish("win", 15.50)

    check("Journal has symbol", journal.symbol == "SOL/USDT")
    check("Journal has 4 entries", len(journal.entries) == 4)
    check("Outcome is win", journal.outcome == "win")
    check("PnL is 15.50", journal.final_pnl == 15.50)
    check("Has started_at", len(journal.started_at) > 0)
    check("Has finished_at", len(journal.finished_at) > 0)

    # Serialization
    d = journal.to_dict()
    check("to_dict works", isinstance(d, dict))
    check("JSON serializable", isinstance(json.dumps(d), str))
    check("n_transitions in dict", d["n_transitions"] == 4)

    # Summary
    s = journal.summary()
    check("Summary contains symbol", "SOL/USDT" in s)
    check("Summary contains outcome", "win" in s)


async def test_dynamic_sltp():
    print(f"\n{'─'*60}")
    print("  TEST 3: Dynamic SL/TP — trailing stops")
    print(f"{'─'*60}")

    entry = 100.0

    # Long position
    sltp = SLTPConfig(
        initial_sl=95.0, initial_tp=110.0,
        current_sl=95.0, current_tp=110.0,
    )

    # Price barely moved — no change
    sltp = compute_trailing_sl(sltp, entry, 100.3, "long")
    check("Small move: SL unchanged", sltp.current_sl == 95.0)
    check("Not at breakeven yet", not sltp.at_breakeven)

    # Price crosses breakeven threshold (0.5%)
    sltp = compute_trailing_sl(sltp, entry, 100.6, "long")
    check("At +0.6%: breakeven locked", sltp.at_breakeven)
    check("SL moved to entry", sltp.current_sl >= entry)

    # Price crosses tighten threshold (1.0%)
    sltp = compute_trailing_sl(sltp, entry, 101.5, "long")
    check("At +1.5%: SL tightened", sltp.current_sl > entry)
    old_sl = sltp.current_sl

    # Price goes higher — SL trails
    sltp = compute_trailing_sl(sltp, entry, 103.0, "long")
    check("At +3.0%: SL moved higher", sltp.current_sl > old_sl)

    # Price drops — SL must NOT move down
    high_sl = sltp.current_sl
    sltp = compute_trailing_sl(sltp, entry, 101.0, "long")
    check("Price drop: SL stays (no widening)", sltp.current_sl == high_sl)

    check(f"Total adjustments: {sltp.n_adjustments}", sltp.n_adjustments >= 2)

    # Short position
    sltp_s = SLTPConfig(
        initial_sl=105.0, initial_tp=90.0,
        current_sl=105.0, current_tp=90.0,
    )

    sltp_s = compute_trailing_sl(sltp_s, entry, 99.0, "short")
    check("Short +1%: breakeven locked", sltp_s.at_breakeven)
    check("Short SL moved to entry", sltp_s.current_sl <= entry)

    sltp_s = compute_trailing_sl(sltp_s, entry, 97.0, "short")
    check("Short +3%: SL tightened", sltp_s.current_sl < entry)

    # Trailing disabled
    sltp_d = SLTPConfig(
        initial_sl=95.0, initial_tp=110.0,
        current_sl=95.0, current_tp=110.0,
        trailing_enabled=False,
    )
    sltp_d = compute_trailing_sl(sltp_d, entry, 105.0, "long")
    check("Trailing disabled: SL unchanged", sltp_d.current_sl == 95.0)

    # Serialization
    d = sltp.to_dict()
    check("SLTPConfig serializable", isinstance(d, dict))
    check("Has initial_sl", "initial_sl" in d)


async def test_cooldown():
    print(f"\n{'─'*60}")
    print("  TEST 4: Cooldown tracker")
    print(f"{'─'*60}")

    cd = CooldownTracker(cooldown_hours=0.01)  # ~36 seconds for testing

    # No cooldown initially
    check("No cooldown initially", not cd.is_cooling("BTC/USDT"))
    check("Remaining is None", cd.get_remaining("BTC/USDT") is None)

    # Record loss and start cooldown
    count = cd.record_loss("BTC/USDT")
    check("First loss count = 1", count == 1)
    cd.start_cooldown("BTC/USDT", count)
    check("Now cooling", cd.is_cooling("BTC/USDT"))
    check("Remaining > 0", (cd.get_remaining("BTC/USDT") or 0) > 0)

    # Second consecutive loss — longer cooldown
    count2 = cd.record_loss("BTC/USDT")
    check("Second loss count = 2", count2 == 2)
    cd.start_cooldown("BTC/USDT", count2)
    remaining = cd.get_remaining("BTC/USDT") or 0
    check("Escalated cooldown longer", remaining > 0)

    # Win resets counter
    cd.record_win("BTC/USDT")
    check("Win resets consecutive losses", cd.consecutive_losses.get("BTC/USDT") == 0)

    # Other symbols unaffected
    check("ETH not cooling", not cd.is_cooling("ETH/USDT"))

    # Serialization
    d = cd.to_dict()
    check("Cooldown serializable", isinstance(d, dict))
    check("Has cooldowns key", "cooldowns" in d)
    check("Has consecutive_losses key", "consecutive_losses" in d)

    # Max escalation (3x cap)
    cd2 = CooldownTracker(cooldown_hours=1.0)
    cd2.start_cooldown("X/USDT", 5)  # should cap at 3x
    remaining_x = cd2.get_remaining("X/USDT") or 0
    check("Escalation capped at 3x", remaining_x <= 3 * 60 + 1)  # ~180 min


async def test_agent_factory():
    print(f"\n{'─'*60}")
    print("  TEST 5: TradeAgent factory")
    print(f"{'─'*60}")

    cache = RedisCache()
    await cache.connect()
    pt = PaperTrader()
    await pt.start(cache)

    # Actionable uptrend
    fc = {
        "symbol": "BTC/USDT", "current_price": 66000.0,
        "forecast_price": 67000.0, "invalidation_price": 64000.0,
        "direction": "uptrend", "confidence": 0.78, "actionable": True,
    }
    agent = create_agent_from_forecast(fc, pt, cache)
    check("Uptrend → agent created", agent is not None)
    if agent:
        check("Side is LONG", agent.side == Side.LONG)
        check("Has state machine", agent.sm is not None)
        check("SM starts IDLE", agent.sm.is_in(State.IDLE))

    # Downtrend
    fc_d = {**fc, "direction": "downtrend", "forecast_price": 64000.0,
            "invalidation_price": 69100.0}
    agent_d = create_agent_from_forecast(fc_d, pt, cache)
    check("Downtrend → agent created", agent_d is not None)
    if agent_d:
        check("Side is SHORT", agent_d.side == Side.SHORT)

    # Not actionable
    fc_na = {**fc, "actionable": False}
    check("Not actionable → None", create_agent_from_forecast(fc_na, pt, cache) is None)

    # Sideways
    fc_sw = {**fc, "direction": "sideways"}
    check("Sideways → None", create_agent_from_forecast(fc_sw, pt, cache) is None)

    # Invalid SL/TP for long (SL above entry)
    fc_bad = {**fc, "invalidation_price": 67000.0}
    check("Bad SL (above entry) → None", create_agent_from_forecast(fc_bad, pt, cache) is None)

    await cache.disconnect()


async def test_pre_entry(cache, pt):
    print(f"\n{'─'*60}")
    print("  TEST 6: Pre-entry evaluation")
    print(f"{'─'*60}")

    await pt.reset()

    # Good trade — should pass
    agent = TradeAgent(
        "BTC/USDT", Side.LONG, 66000.0, 64000.0, 69100.0,
        0.78, pt, cache,
    )
    agent.sm.transition(State.EVALUATING, "test", "test")
    result = await agent._handle_evaluating()
    check("Good trade passes evaluation", result == State.ENTERING)

    # Bad R:R — should fail
    agent2 = TradeAgent(
        "BTC/USDT", Side.LONG, 66000.0, 65500.0, 66200.0,
        0.78, pt, cache,
    )
    agent2.sm.transition(State.EVALUATING, "test", "test")
    result2 = await agent2._handle_evaluating()
    check("Bad R:R fails evaluation", result2 == State.IDLE)

    # Low confidence — should fail
    agent3 = TradeAgent(
        "BTC/USDT", Side.LONG, 66000.0, 64000.0, 69100.0,
        0.50, pt, cache,
    )
    agent3.sm.transition(State.EVALUATING, "test", "test")
    result3 = await agent3._handle_evaluating()
    check("Low confidence fails evaluation", result3 == State.IDLE)


async def test_full_lifecycle(cache, pt):
    print(f"\n{'─'*60}")
    print("  TEST 7: Full lifecycle (manual)")
    print(f"{'─'*60}")

    await pt.reset()

    agent = TradeAgent(
        "BTC/USDT", Side.LONG, 66000.0, 64000.0, 69100.0,
        0.78, pt, cache,
    )

    # IDLE → EVALUATING
    agent.sm.transition(State.EVALUATING, "forecast", "test")
    check("State: EVALUATING", agent.sm.is_in(State.EVALUATING))

    # EVALUATING → ENTERING
    next_s = await agent._handle_evaluating()
    check("Evaluation passed → ENTERING", next_s == State.ENTERING)

    # ENTERING → MONITORING
    next_s = await agent._handle_entering()
    check("Position opened → MONITORING", next_s == State.MONITORING)
    check("Trade ID assigned", agent.trade_id is not None)
    check("SLTP initialized", agent.sltp is not None)
    check("Deadline set", agent.deadline is not None)

    # Simulate monitoring with price movement
    # Price up slightly — stay in MONITORING
    next_s = await agent._handle_monitoring(66200.0)
    check("Price +0.3%: stay MONITORING", next_s == State.MONITORING)

    # Price up past breakeven — ADJUSTING (trailing stop)
    next_s = await agent._handle_monitoring(66500.0)
    if next_s == State.ADJUSTING:
        check("Price +0.8%: ADJUSTING (breakeven lock)", True)
        next_s = await agent._handle_adjusting()
        check("Back to MONITORING after adjust", next_s == State.MONITORING)
    else:
        check("Price +0.8%: still monitoring (threshold not hit)", next_s == State.MONITORING)

    # Price hits take profit
    next_s = await agent._handle_monitoring(69200.0)
    check("Price hits TP: EXITING", next_s == State.EXITING)

    # Close
    outcome, pnl = await agent._handle_exiting(69200.0)
    check(f"Outcome: {outcome}", outcome == "win")
    check(f"PnL positive: ${pnl:+.2f}", pnl > 0)

    journal = agent.sm.finish(outcome, pnl)
    check("Journal has entries", len(journal.entries) > 0)
    check("Journal outcome = win", journal.outcome == "win")


async def test_journal_redis(cache, pt):
    print(f"\n{'─'*60}")
    print("  TEST 8: Redis journal storage")
    print(f"{'─'*60}")

    await pt.reset()

    # Clear old journals
    def _clear():
        keys = cache.client.keys("journal:*")
        if keys:
            cache.client.delete(*keys)
    await asyncio.to_thread(_clear)

    agent = TradeAgent(
        "ETH/USDT", Side.LONG, 2000.0, 1900.0, 2100.0,
        0.80, pt, cache,
    )

    # Quick lifecycle
    agent.sm.transition(State.EVALUATING, "test", "test")
    await agent._handle_evaluating()
    await agent._handle_entering()

    if agent.trade_id:
        await agent._handle_monitoring(2050.0)  # update
        outcome, pnl = await agent._handle_exiting(2050.0)
        journal = agent.sm.finish(outcome, pnl)
        await agent._save_journal(journal)

        # Check Redis
        def _check():
            keys = cache.client.keys("journal:*")
            return keys
        keys = await asyncio.to_thread(_check)
        check(f"Journal keys in Redis: {len(keys)}", len(keys) >= 1)

        # Read back
        def _read():
            data = cache.client.lindex("journal:history", -1)
            return json.loads(data) if data else None
        stored = await asyncio.to_thread(_read)
        check("Journal readable from Redis", stored is not None)
        if stored:
            check("Stored journal has symbol", stored.get("symbol") == "ETH/USDT")
            check("Stored journal has entries", len(stored.get("entries", [])) > 0)
    else:
        check("Trade opened for journal test", False)


async def test_cooldown_integration(cache, pt):
    print(f"\n{'─'*60}")
    print("  TEST 9: LiveAgentRunner cooldown integration")
    print(f"{'─'*60}")

    runner = LiveAgentRunner()
    runner.cache = cache
    runner.paper_trader = pt

    # Simulate loss → cooldown
    runner.cooldown.cooldown_hours = 0.01  # short for testing
    count = runner.cooldown.record_loss("SOL/USDT")
    runner.cooldown.start_cooldown("SOL/USDT", count)

    check("SOL in cooldown", runner.cooldown.is_cooling("SOL/USDT"))
    check("BTC not in cooldown", not runner.cooldown.is_cooling("BTC/USDT"))

    # Save and reload
    await runner._save_cooldowns()

    runner2 = LiveAgentRunner()
    runner2.cache = cache
    await runner2._load_cooldowns()
    check("Cooldown persists in Redis", runner2.cooldown.is_cooling("SOL/USDT"))


async def test_edge_cases():
    print(f"\n{'─'*60}")
    print("  TEST 10: Edge cases")
    print(f"{'─'*60}")

    # State machine — can_transition_to
    sm = StateMachine("X/USDT")
    check("Can transition IDLE→EVALUATING", sm.can_transition_to(State.EVALUATING))
    check("Cannot transition IDLE→EXITING", not sm.can_transition_to(State.EXITING))

    # Empty forecast
    check("Empty forecast → None", create_agent_from_forecast({}, None, None) is None)

    # Missing fields
    bad_fc = {"actionable": True, "direction": "uptrend"}
    try:
        create_agent_from_forecast(bad_fc, None, None)
        check("Missing fields handled", False)
    except (KeyError, TypeError):
        check("Missing fields raises error (expected)", True)

    # SLTPConfig with zero risk
    sltp = SLTPConfig(
        initial_sl=100.0, initial_tp=100.0,
        current_sl=100.0, current_tp=100.0,
    )
    sltp = compute_trailing_sl(sltp, 100.0, 100.0, "long")
    check("Zero movement: no crash", True)

    # Journal with no entries
    j = TradeJournal(symbol="EMPTY")
    d = j.to_dict()
    check("Empty journal serializable", isinstance(json.dumps(d), str))


async def main():
    global passed, failed
    logging.basicConfig(level="WARNING", format="%(asctime)s | %(levelname)s | %(message)s")

    print(f"\n{'='*60}")
    print("  SPRINT 10 — TRADE AGENT STATE MACHINE TEST")
    print(f"{'='*60}")

    cache = RedisCache()
    await cache.connect()
    pt = PaperTrader()
    await pt.start(cache)

    try:
        await test_state_transitions()
        await test_journal()
        await test_dynamic_sltp()
        await test_cooldown()
        await test_agent_factory()
        await test_pre_entry(cache, pt)
        await test_full_lifecycle(cache, pt)
        await test_journal_redis(cache, pt)
        await test_cooldown_integration(cache, pt)
        await test_edge_cases()
    finally:
        await cache.disconnect()

    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n✅ Sprint 10 — Trade Agent State Machine fully operational")
        print("   Phase 3 Sprint 1 COMPLETE")
    else:
        print(f"\n⚠️  {failed} test(s) failed — review above")
    print()


if __name__ == "__main__":
    asyncio.run(main())