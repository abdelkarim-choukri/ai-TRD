"""
state_machine.py — Agent Layer
Sprint 10: Trade Agent State Machine core.

Defines explicit states, valid transitions, and trade journal
for the upgraded Trade Agent. Replaces the simple while-loop
with a proper state machine that tracks every decision.

States:
    IDLE        — no trade, waiting for actionable forecast
    EVALUATING  — received forecast, running pre-entry checks
    ENTERING    — opening position via PaperTrader
    MONITORING  — position open, checking SL/TP every cycle
    ADJUSTING   — modifying SL/TP (trailing stop, new forecast)
    EXITING     — closing position (SL/TP/timeout triggered)
    COOLDOWN    — after loss, waiting N hours before re-entry

Location: src/agent/state_machine.py
"""

import logging
from enum import Enum
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class State(str, Enum):
    IDLE        = "idle"
    EVALUATING  = "evaluating"
    ENTERING    = "entering"
    MONITORING  = "monitoring"
    ADJUSTING   = "adjusting"
    EXITING     = "exiting"
    COOLDOWN    = "cooldown"


# Valid state transitions
TRANSITIONS: Dict[State, Set[State]] = {
    State.IDLE:        {State.EVALUATING},
    State.EVALUATING:  {State.ENTERING, State.IDLE},
    State.ENTERING:    {State.MONITORING, State.IDLE},
    State.MONITORING:  {State.ADJUSTING, State.EXITING},
    State.ADJUSTING:   {State.MONITORING},
    State.EXITING:     {State.COOLDOWN, State.IDLE},
    State.COOLDOWN:    {State.IDLE},
}


@dataclass
class JournalEntry:
    """Records a single decision or event in the trade lifecycle."""
    timestamp:   str
    state_from:  str
    state_to:    str
    event:       str      # what triggered the transition
    reason:      str      # why this decision was made
    data:        dict     # relevant numbers (price, confidence, etc.)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TradeJournal:
    """
    Complete record of a trade's lifecycle.
    Every state transition is logged with reasoning.
    """
    symbol:       str
    trade_id:     Optional[str] = None
    entries:      List[JournalEntry] = field(default_factory=list)
    started_at:   str = ""
    finished_at:  str = ""
    outcome:      str = ""   # "win", "loss", "breakeven", "rejected", "cancelled"
    final_pnl:    float = 0.0

    def log(
        self,
        state_from: State,
        state_to: State,
        event: str,
        reason: str,
        data: Optional[dict] = None,
    ) -> None:
        entry = JournalEntry(
            timestamp=  datetime.now(timezone.utc).isoformat(),
            state_from= state_from.value,
            state_to=   state_to.value,
            event=      event,
            reason=     reason,
            data=       data or {},
        )
        self.entries.append(entry)
        logger.debug(
            f"[{self.symbol}] {state_from.value} → {state_to.value} | "
            f"{event}: {reason}"
        )

    def to_dict(self) -> dict:
        return {
            "symbol":      self.symbol,
            "trade_id":    self.trade_id,
            "started_at":  self.started_at,
            "finished_at": self.finished_at,
            "outcome":     self.outcome,
            "final_pnl":   self.final_pnl,
            "entries":     [e.to_dict() for e in self.entries],
            "n_transitions": len(self.entries),
        }

    def summary(self) -> str:
        return (
            f"{self.symbol} | {self.outcome} | "
            f"pnl=${self.final_pnl:+.2f} | "
            f"{len(self.entries)} transitions"
        )


class StateMachine:
    """
    Manages state transitions with validation and journaling.

    Usage:
        sm = StateMachine("BTC/USDT")
        sm.transition(State.EVALUATING, "forecast_received", "Actionable forecast")
        sm.transition(State.ENTERING, "checks_passed", "All pre-entry checks OK")
    """

    def __init__(self, symbol: str) -> None:
        self.symbol  = symbol
        self.state   = State.IDLE
        self.journal = TradeJournal(
            symbol=symbol,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

    def transition(
        self,
        to_state: State,
        event: str,
        reason: str,
        data: Optional[dict] = None,
    ) -> bool:
        """
        Attempts a state transition. Returns True if valid, False if rejected.
        Invalid transitions are logged but don't crash.
        """
        valid_targets = TRANSITIONS.get(self.state, set())

        if to_state not in valid_targets:
            logger.warning(
                f"[{self.symbol}] Invalid transition: "
                f"{self.state.value} → {to_state.value} "
                f"(valid: {[s.value for s in valid_targets]})"
            )
            return False

        from_state = self.state
        self.state = to_state
        self.journal.log(from_state, to_state, event, reason, data)

        logger.info(
            f"[{self.symbol}] {from_state.value} → {to_state.value} | {event}"
        )
        return True

    def is_in(self, state: State) -> bool:
        return self.state == state

    def can_transition_to(self, state: State) -> bool:
        return state in TRANSITIONS.get(self.state, set())

    def finish(self, outcome: str, pnl: float = 0.0) -> TradeJournal:
        """Finalizes the journal with outcome and returns it."""
        self.journal.finished_at = datetime.now(timezone.utc).isoformat()
        self.journal.outcome = outcome
        self.journal.final_pnl = pnl
        return self.journal


# ── Dynamic SL/TP Configuration ──────────────────────────────

@dataclass
class SLTPConfig:
    """
    Dynamic stop-loss / take-profit configuration.
    Supports trailing stops and profit-based tightening.
    """
    initial_sl:           float    # original stop loss price
    initial_tp:           float    # original take profit price
    current_sl:           float    # current (possibly tightened) SL
    current_tp:           float    # current TP
    trailing_enabled:     bool  = True
    trailing_pct:         float = 0.5    # move SL by 50% of profit gained
    breakeven_threshold:  float = 0.005  # move SL to entry after +0.5%
    tighten_threshold:    float = 0.01   # tighten SL after +1.0% profit
    at_breakeven:         bool  = False
    n_adjustments:        int   = 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_trailing_sl(
    config: SLTPConfig,
    entry_price: float,
    current_price: float,
    side: str,   # "long" or "short"
) -> SLTPConfig:
    """
    Computes updated SL based on trailing stop logic.

    Rules:
    1. Once profit exceeds breakeven_threshold, move SL to entry (lock in breakeven)
    2. Once profit exceeds tighten_threshold, trail SL by trailing_pct of profit
    3. SL can only move in the favorable direction (never widens)
    """
    if not config.trailing_enabled:
        return config

    if side == "long":
        profit_pct = (current_price - entry_price) / entry_price
        new_sl = config.current_sl

        # Step 1: Breakeven lock
        if profit_pct >= config.breakeven_threshold and not config.at_breakeven:
            new_sl = max(new_sl, entry_price)
            config.at_breakeven = True
            config.n_adjustments += 1

        # Step 2: Trail SL
        if profit_pct >= config.tighten_threshold:
            trail_sl = entry_price + (current_price - entry_price) * config.trailing_pct
            if trail_sl > new_sl:
                new_sl = trail_sl
                config.n_adjustments += 1

        # SL only moves up for longs
        config.current_sl = max(config.current_sl, round(new_sl, 2))

    else:  # short
        profit_pct = (entry_price - current_price) / entry_price
        new_sl = config.current_sl

        if profit_pct >= config.breakeven_threshold and not config.at_breakeven:
            new_sl = min(new_sl, entry_price)
            config.at_breakeven = True
            config.n_adjustments += 1

        if profit_pct >= config.tighten_threshold:
            trail_sl = entry_price - (entry_price - current_price) * config.trailing_pct
            if trail_sl < new_sl:
                new_sl = trail_sl
                config.n_adjustments += 1

        config.current_sl = min(config.current_sl, round(new_sl, 2))

    return config


# ── Cooldown Tracker ──────────────────────────────────────────

@dataclass
class CooldownTracker:
    """
    Tracks per-symbol cooldowns after losses.
    Prevents revenge trading on the same pair.
    """
    cooldowns:     Dict[str, str]   = field(default_factory=dict)  # symbol → expiry ISO
    cooldown_hours: float = 2.0     # hours to cool down after a loss
    consecutive_losses: Dict[str, int] = field(default_factory=dict)

    def start_cooldown(self, symbol: str, consecutive: int = 1) -> None:
        """Start cooldown for a symbol. Longer cooldown for consecutive losses."""
        from datetime import timedelta
        hours = self.cooldown_hours * min(consecutive, 3)  # max 3x
        expiry = datetime.now(timezone.utc) + timedelta(hours=hours)
        self.cooldowns[symbol] = expiry.isoformat()
        self.consecutive_losses[symbol] = consecutive
        logger.info(
            f"[{symbol}] Cooldown started: {hours:.0f}h "
            f"(consecutive losses: {consecutive})"
        )

    def is_cooling(self, symbol: str) -> bool:
        """Check if a symbol is still in cooldown."""
        expiry_str = self.cooldowns.get(symbol)
        if expiry_str is None:
            return False

        expiry = datetime.fromisoformat(expiry_str)
        if datetime.now(timezone.utc) >= expiry:
            del self.cooldowns[symbol]
            return False

        return True

    def get_remaining(self, symbol: str) -> Optional[float]:
        """Returns remaining cooldown minutes, or None if not cooling."""
        expiry_str = self.cooldowns.get(symbol)
        if expiry_str is None:
            return None

        expiry = datetime.fromisoformat(expiry_str)
        remaining = (expiry - datetime.now(timezone.utc)).total_seconds() / 60
        return max(0, remaining)

    def record_loss(self, symbol: str) -> int:
        """Records a loss and returns the consecutive loss count."""
        count = self.consecutive_losses.get(symbol, 0) + 1
        self.consecutive_losses[symbol] = count
        return count

    def record_win(self, symbol: str) -> None:
        """Resets consecutive loss counter on a win."""
        self.consecutive_losses[symbol] = 0

    def to_dict(self) -> dict:
        return {
            "cooldowns": self.cooldowns.copy(),
            "consecutive_losses": self.consecutive_losses.copy(),
        }