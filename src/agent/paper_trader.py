"""
paper_trader.py — Agent Layer
Sprint 4: Paper trading execution engine.

Simulates order execution without touching the real exchange.
Tracks portfolio balance, open positions, and trade history.
All state stored in Redis so it persists across restarts.

The AI never touches the exchange directly — this is the
simulation layer that the Trade Agent interacts with.

Location: src/agent/paper_trader.py
"""

import logging
import asyncio
import json
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from enum import Enum

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.data.cache import RedisCache

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
STARTING_BALANCE     = 10000.0   # $10,000 paper balance
MAX_POSITION_SIZE    = 0.02      # 2% of portfolio per trade
MAX_CONCURRENT       = 3         # max open trades at once
DAILY_LOSS_CAP       = 0.05      # 5% daily loss = stop trading
REDIS_PREFIX         = "paper"
REDIS_TTL            = 86400 * 7 # 7 days


class Side(str, Enum):
    LONG  = "long"
    SHORT = "short"


class TradeStatus(str, Enum):
    OPEN   = "open"
    CLOSED = "closed"


@dataclass
class Position:
    """Represents a single open or closed paper trade."""
    trade_id:       str
    symbol:         str
    side:           Side
    entry_price:    float
    current_price:  float
    quantity:        float       # in base currency (e.g. BTC)
    position_value: float       # in USDT
    stop_loss:      float
    take_profit:    float
    status:         TradeStatus
    pnl:            float       # unrealized if open, realized if closed
    pnl_pct:        float
    opened_at:      str
    closed_at:      Optional[str] = None
    close_reason:   Optional[str] = None  # 'stop_loss', 'take_profit', 'timeout', 'manual'
    forecast_conf:  float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["side"]   = self.side.value
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        d["side"]   = Side(d["side"])
        d["status"] = TradeStatus(d["status"])
        return cls(**d)


@dataclass
class Portfolio:
    """Tracks overall paper trading state."""
    balance:          float                   # available cash
    starting_balance: float
    total_pnl:        float = 0.0
    total_trades:     int   = 0
    winning_trades:   int   = 0
    losing_trades:    int   = 0
    daily_pnl:        float = 0.0
    daily_date:       str   = ""
    open_positions:   Dict[str, Position] = field(default_factory=dict)
    trade_history:    List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "balance":          round(self.balance, 2),
            "starting_balance": self.starting_balance,
            "total_pnl":        round(self.total_pnl, 2),
            "total_trades":     self.total_trades,
            "winning_trades":   self.winning_trades,
            "losing_trades":    self.losing_trades,
            "daily_pnl":        round(self.daily_pnl, 2),
            "daily_date":       self.daily_date,
            "win_rate":         round(self.winning_trades / max(self.total_trades, 1), 4),
            "open_count":       len(self.open_positions),
        }


class PaperTrader:
    """
    Paper trading execution engine.
    Simulates fills at current market price.
    Manages portfolio and enforces risk limits.
    """

    def __init__(self) -> None:
        self.cache:     Optional[RedisCache] = None
        self.portfolio: Portfolio = Portfolio(
            balance=STARTING_BALANCE,
            starting_balance=STARTING_BALANCE,
        )
        self._trade_counter: int = 0

    async def start(self, cache: RedisCache) -> None:
        """Initialize with a shared Redis connection."""
        self.cache = cache
        await self._load_state()
        logger.info(
            f"PaperTrader started — balance: ${self.portfolio.balance:.2f}, "
            f"open positions: {len(self.portfolio.open_positions)}"
        )

    async def _load_state(self) -> None:
        """Load portfolio state from Redis if it exists."""
        def _get():
            data = self.cache.client.get(f"{REDIS_PREFIX}:portfolio")
            return json.loads(data) if data else None

        state = await asyncio.to_thread(_get)
        if state:
            self.portfolio.balance          = state.get("balance", STARTING_BALANCE)
            self.portfolio.starting_balance = state.get("starting_balance", STARTING_BALANCE)
            self.portfolio.total_pnl        = state.get("total_pnl", 0.0)
            self.portfolio.total_trades     = state.get("total_trades", 0)
            self.portfolio.winning_trades   = state.get("winning_trades", 0)
            self.portfolio.losing_trades    = state.get("losing_trades", 0)
            self.portfolio.daily_pnl        = state.get("daily_pnl", 0.0)
            self.portfolio.daily_date       = state.get("daily_date", "")
            logger.info("Portfolio state loaded from Redis")

        # Load open positions
        def _get_positions():
            keys = self.cache.client.keys(f"{REDIS_PREFIX}:position:*")
            positions = {}
            for k in keys:
                data = self.cache.client.get(k)
                if data:
                    pos = Position.from_dict(json.loads(data))
                    if pos.status == TradeStatus.OPEN:
                        positions[pos.trade_id] = pos
            return positions

        self.portfolio.open_positions = await asyncio.to_thread(_get_positions)

    async def _save_state(self) -> None:
        """Persist portfolio state to Redis."""
        def _set():
            self.cache.client.setex(
                f"{REDIS_PREFIX}:portfolio",
                REDIS_TTL,
                json.dumps(self.portfolio.to_dict()),
            )

        await asyncio.to_thread(_set)

    async def _save_position(self, pos: Position) -> None:
        """Persist a position to Redis."""
        def _set():
            self.cache.client.setex(
                f"{REDIS_PREFIX}:position:{pos.trade_id}",
                REDIS_TTL,
                json.dumps(pos.to_dict()),
            )

        await asyncio.to_thread(_set)

    def _reset_daily_pnl(self) -> None:
        """Reset daily P&L tracking at midnight."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.portfolio.daily_date != today:
            self.portfolio.daily_pnl  = 0.0
            self.portfolio.daily_date = today

    # ── Risk Checks ───────────────────────────────────────────

    def check_can_trade(self) -> tuple:
        """
        Runs all risk checks before opening a new trade.
        Returns (can_trade: bool, reason: str).
        """
        self._reset_daily_pnl()

        # Check max concurrent trades
        open_count = len(self.portfolio.open_positions)
        if open_count >= MAX_CONCURRENT:
            return False, f"Max concurrent trades reached ({open_count}/{MAX_CONCURRENT})"

        # Check daily loss cap
        daily_loss_pct = abs(self.portfolio.daily_pnl) / self.portfolio.starting_balance
        if self.portfolio.daily_pnl < 0 and daily_loss_pct >= DAILY_LOSS_CAP:
            return False, f"Daily loss cap hit ({daily_loss_pct:.1%} >= {DAILY_LOSS_CAP:.0%})"

        # Check minimum balance
        if self.portfolio.balance < self.portfolio.starting_balance * 0.1:
            return False, "Balance below 10% of starting — trading halted"

        return True, "OK"

    def calculate_position_size(self, price: float) -> tuple:
        """
        Calculates position size based on risk limits.
        Returns (quantity, position_value).
        """
        position_value = self.portfolio.balance * MAX_POSITION_SIZE
        quantity = position_value / price
        return round(quantity, 8), round(position_value, 2)

    # ── Trade Execution ───────────────────────────────────────

    async def open_trade(
        self,
        symbol: str,
        side: Side,
        price: float,
        stop_loss: float,
        take_profit: float,
        confidence: float = 0.0,
    ) -> Optional[Position]:
        """
        Opens a paper trade at the given price.

        Args:
            symbol:      Trading pair e.g. 'BTC/USDT'
            side:        Side.LONG or Side.SHORT
            price:       Entry price (current market price)
            stop_loss:   Stop loss price
            take_profit: Take profit price
            confidence:  Forecast confidence that triggered this trade

        Returns:
            Position if opened, None if risk check fails.
        """
        # Risk check
        can_trade, reason = self.check_can_trade()
        if not can_trade:
            logger.warning(f"{symbol}: Cannot open trade — {reason}")
            return None

        # Check no duplicate position on same symbol
        for pos in self.portfolio.open_positions.values():
            if pos.symbol == symbol:
                logger.warning(f"{symbol}: Already have an open position")
                return None

        # Calculate size
        quantity, position_value = self.calculate_position_size(price)

        # Generate trade ID
        self._trade_counter += 1
        trade_id = f"T{self._trade_counter:04d}_{symbol.replace('/', '')}_{datetime.now(timezone.utc).strftime('%H%M%S')}"

        # Create position
        pos = Position(
            trade_id=       trade_id,
            symbol=         symbol,
            side=           side,
            entry_price=    round(price, 2),
            current_price=  round(price, 2),
            quantity=       quantity,
            position_value= position_value,
            stop_loss=      round(stop_loss, 2),
            take_profit=    round(take_profit, 2),
            status=         TradeStatus.OPEN,
            pnl=            0.0,
            pnl_pct=        0.0,
            opened_at=      datetime.now(timezone.utc).isoformat(),
            forecast_conf=  confidence,
        )

        # Deduct from balance
        self.portfolio.balance -= position_value
        self.portfolio.open_positions[trade_id] = pos

        await self._save_position(pos)
        await self._save_state()

        logger.info(
            f"OPENED {side.value.upper()} {symbol} @ {price:.2f} | "
            f"qty={quantity:.6f} | val=${position_value:.2f} | "
            f"SL={stop_loss:.2f} | TP={take_profit:.2f} | "
            f"ID={trade_id}"
        )

        return pos

    async def update_position(
        self, trade_id: str, current_price: float
    ) -> Optional[Position]:
        """
        Updates P&L for an open position with the current price.
        Returns updated Position or None if not found.
        """
        pos = self.portfolio.open_positions.get(trade_id)
        if pos is None:
            return None

        pos.current_price = round(current_price, 2)

        # Calculate unrealized P&L
        if pos.side == Side.LONG:
            pos.pnl = (current_price - pos.entry_price) * pos.quantity
        else:
            pos.pnl = (pos.entry_price - current_price) * pos.quantity

        pos.pnl     = round(pos.pnl, 2)
        pos.pnl_pct = round(pos.pnl / pos.position_value, 4) if pos.position_value > 0 else 0.0

        await self._save_position(pos)
        return pos

    async def close_trade(
        self, trade_id: str, price: float, reason: str
    ) -> Optional[Position]:
        """
        Closes an open trade at the given price.

        Args:
            trade_id: The trade ID to close
            price:    Close price
            reason:   Why it closed ('stop_loss', 'take_profit', 'timeout', 'manual')

        Returns:
            Closed Position with realized P&L.
        """
        pos = self.portfolio.open_positions.get(trade_id)
        if pos is None:
            logger.warning(f"Trade {trade_id} not found in open positions")
            return None

        pos.current_price = round(price, 2)

        # Calculate realized P&L
        if pos.side == Side.LONG:
            pos.pnl = (price - pos.entry_price) * pos.quantity
        else:
            pos.pnl = (pos.entry_price - price) * pos.quantity

        pos.pnl          = round(pos.pnl, 2)
        pos.pnl_pct      = round(pos.pnl / pos.position_value, 4) if pos.position_value > 0 else 0.0
        pos.status        = TradeStatus.CLOSED
        pos.closed_at     = datetime.now(timezone.utc).isoformat()
        pos.close_reason  = reason

        # Update portfolio
        self.portfolio.balance += pos.position_value + pos.pnl
        self.portfolio.total_pnl += pos.pnl
        self.portfolio.total_trades += 1
        self.portfolio.daily_pnl += pos.pnl

        if pos.pnl > 0:
            self.portfolio.winning_trades += 1
        elif pos.pnl < 0:
            self.portfolio.losing_trades += 1

        # Move from open to history
        del self.portfolio.open_positions[trade_id]
        self.portfolio.trade_history.append(pos.to_dict())

        # Keep history in Redis
        await self._save_position(pos)
        await self._save_state()
        await self._save_history(pos)

        icon = "🟢" if pos.pnl >= 0 else "🔴"
        logger.info(
            f"{icon} CLOSED {pos.side.value.upper()} {pos.symbol} @ {price:.2f} | "
            f"entry={pos.entry_price:.2f} | "
            f"pnl=${pos.pnl:+.2f} ({pos.pnl_pct:+.2%}) | "
            f"reason={reason} | ID={trade_id}"
        )

        return pos

    async def _save_history(self, pos: Position) -> None:
        """Append closed trade to history list in Redis."""
        def _append():
            self.cache.client.rpush(
                f"{REDIS_PREFIX}:history",
                json.dumps(pos.to_dict()),
            )
            self.cache.client.expire(f"{REDIS_PREFIX}:history", REDIS_TTL)

        await asyncio.to_thread(_append)

    # ── Query Methods ─────────────────────────────────────────

    def get_open_positions(self) -> Dict[str, Position]:
        """Returns all currently open positions."""
        return self.portfolio.open_positions.copy()

    def get_portfolio_summary(self) -> dict:
        """Returns portfolio summary for monitoring."""
        return {
            **self.portfolio.to_dict(),
            "open_positions": {
                tid: pos.to_dict()
                for tid, pos in self.portfolio.open_positions.items()
            },
        }

    async def reset(self) -> None:
        """Resets paper trading to starting state. For testing only."""
        self.portfolio = Portfolio(
            balance=STARTING_BALANCE,
            starting_balance=STARTING_BALANCE,
        )
        self._trade_counter = 0

        def _clear():
            keys = self.cache.client.keys(f"{REDIS_PREFIX}:*")
            if keys:
                self.cache.client.delete(*keys)

        await asyncio.to_thread(_clear)
        await self._save_state()
        logger.info("PaperTrader reset to starting state")