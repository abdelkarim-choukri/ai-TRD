"""
meta_model.py — Models Layer
Meta-Model v2 (Arbiter) with LightGBM stacker upgrade.

Auto-detects trained stacker models per pair:
  - If stacker found → v2_stacker (learned aggregation)
  - If not found → v1_weighted_avg (fallback)

The v1 fallback ensures the system always works, even before
the stacker is trained. After training, the stacker automatically
takes over for pairs that have stacker models.

Specialist weights (v1 fallback):
  Trend 0.25, Momentum 0.20, Volatility 0.15,
  Volume 0.15, Sentiment 0.15, On-Chain 0.10

Location: src/models/meta_model.py
"""

import logging
from typing import Dict, List
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

SPECIALISTS = {
    "trend":      {"weight": 0.25, "active": True},
    "momentum":   {"weight": 0.20, "active": True},
    "volatility": {"weight": 0.15, "active": True},
    "volume":     {"weight": 0.15, "active": True},
    "sentiment":  {"weight": 0.15, "active": True},
    "onchain":    {"weight": 0.10, "active": True},
}

TRADING_PAIRS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

MIN_CONFIDENCE      = 0.70
TIME_HORIZON        = "6h"
AGREEMENT_THRESHOLD = 0.5
DIRECTION_UP        = "uptrend"
DIRECTION_DOWN      = "downtrend"
DIRECTION_SIDE      = "sideways"


@dataclass
class Forecast:
    symbol: str
    forecast_price: float
    current_price: float
    direction: str
    time_horizon: str
    confidence: float
    price_range: List[float]
    invalidation_price: float
    specialist_agreement: str
    specialists_used: List[str]
    actionable: bool
    generated_at: str
    meta_model_version: str
    def to_dict(self):
        return asdict(self)


class MetaModel:
    def __init__(self) -> None:
        self.specialists = SPECIALISTS.copy()
        self.stackers: Dict[str, object] = {}

        # Try loading v2 stackers
        self._load_stackers()

        if self.stackers:
            self.version = "v2_stacker"
            pairs_with_stacker = list(self.stackers.keys())
            logger.info(
                f"MetaModel v2_stacker initialized — "
                f"{self._count_active()} specialists, "
                f"stackers for: {pairs_with_stacker}"
            )
        else:
            self.version = "v1_weighted_avg"
            logger.info(
                f"MetaModel v1_weighted_avg initialized — "
                f"{self._count_active()} active specialists "
                f"(no stackers found, using weighted average)"
            )

    def _load_stackers(self) -> None:
        """Try to load trained stacker models for all pairs."""
        try:
            from src.models.meta_stacker import MetaStacker
        except ImportError:
            logger.debug("meta_stacker module not found — using v1")
            return

        for pair in TRADING_PAIRS:
            try:
                s = MetaStacker()
                s.load(pair)
                self.stackers[pair] = s
            except FileNotFoundError:
                pass
            except Exception as e:
                logger.warning(f"Failed to load stacker for {pair}: {e}")

    def _count_active(self) -> int:
        return sum(1 for s in self.specialists.values() if s["active"])

    def _normalize_weights(self, active_names):
        raw = {n: self.specialists[n]["weight"] for n in active_names}
        total = sum(raw.values())
        if total == 0:
            return {n: 1.0 / len(active_names) for n in active_names}
        return {n: w / total for n, w in raw.items()}

    def _compute_consensus_v1(self, signals, weights):
        """V1 weighted voting consensus."""
        dv = {DIRECTION_UP: 0.0, DIRECTION_DOWN: 0.0, DIRECTION_SIDE: 0.0}
        dc = {DIRECTION_UP: 0, DIRECTION_DOWN: 0, DIRECTION_SIDE: 0}
        wc, ws = 0.0, 0.0
        for name, sig in signals.items():
            d = sig.get("direction", DIRECTION_SIDE)
            c = float(sig.get("confidence", 0.0))
            w = weights.get(name, 0.0)
            dv[d] += w * c
            dc[d] += 1
            wc += w * c
            ws += w
        consensus = max(dv, key=dv.get)
        return consensus, wc / ws if ws > 0 else 0.0, f"{dc[consensus]} of {len(signals)}"

    def _compute_agreement(self, signals, direction):
        """Count how many specialists agree with the given direction."""
        agreeing = sum(
            1 for sig in signals.values()
            if sig.get("direction", DIRECTION_SIDE) == direction
        )
        return f"{agreeing} of {len(signals)}"

    def _compute_forecast_price(self, cp, direction, confidence, signals):
        atr = 0.0
        for sig in signals.values():
            if "invalidation_price" in sig:
                atr = abs(cp - sig["invalidation_price"]) / 2.0
                if atr > 0:
                    break
        if atr == 0.0:
            atr = cp * 0.01
        move = atr * confidence
        if direction == DIRECTION_UP:
            return round(cp + move, 2), [round(cp - atr*0.3, 2), round(cp + move*1.5, 2)], round(cp - atr*2, 2)
        elif direction == DIRECTION_DOWN:
            return round(cp - move, 2), [round(cp - move*1.5, 2), round(cp + atr*0.3, 2)], round(cp + atr*2, 2)
        else:
            return round(cp, 2), [round(cp - atr, 2), round(cp + atr, 2)], round(cp - atr*1.5, 2)

    def _adaptive_confidence(self, signals, direction, base_confidence):
        """
        Adjust confidence based on specialist agreement and signal consistency.
        
        Factors:
        1. Agreement count: More specialists agreeing = higher confidence
        2. Confidence spread: Lower spread (consistent signals) = higher confidence
        3. Directional strength: Weighted by specialist confidence
        
        Returns adjusted confidence (0.0 - 1.0).
        """
        if not signals:
            return base_confidence

        # Count agreeing specialists
        agreeing = sum(1 for sig in signals.values()
                      if sig.get("direction") == direction)
        total = len(signals)
        agreement_ratio = agreeing / total if total > 0 else 0.0

        # Calculate confidence spread (std dev of confidences)
        confidences = [float(sig.get("confidence", 0.5)) for sig in signals.values()]
        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            spread = sum((c - avg_conf) ** 2 for c in confidences) / len(confidences)
            spread = spread ** 0.5  # std dev
        else:
            spread = 0.0

        # Directional strength (weighted sum of confidences for agreeing specialists)
        directional_strength = sum(
            float(sig.get("confidence", 0.5))
            for sig in signals.values()
            if sig.get("direction") == direction
        ) / total if total > 0 else 0.0

        # Adaptive weights
        # Agreement contributes up to +0.15
        agreement_bonus = agreement_ratio * 0.15
        # Low spread contributes up to +0.10
        spread_bonus = max(0.0, 0.10 - spread * 2.0)
        # Directional strength contributes up to +0.10
        strength_bonus = directional_strength * 0.10

        # Cap total adjustment at +0.25
        total_bonus = min(0.25, agreement_bonus + spread_bonus + strength_bonus)

        adjusted_confidence = min(0.95, base_confidence + total_bonus)

        logger.debug(
            f"Adaptive confidence: base={base_confidence:.3f}, "
            f"agreement={agreement_ratio:.2f}, spread={spread:.3f}, "
            f"strength={directional_strength:.3f}, bonus={total_bonus:.3f}, "
            f"adjusted={adjusted_confidence:.3f}"
        )

        return adjusted_confidence

    def generate_forecast(self, signals, current_price, symbol="UNKNOWN") -> Forecast:
        if not signals:
            return self._empty_forecast(symbol, current_price)

        active = {n: s for n, s in signals.items() if n in self.specialists and self.specialists[n]["active"]}
        if not active:
            return self._empty_forecast(symbol, current_price)

        # Choose v2 stacker or v1 weighted average
        if symbol in self.stackers:
            return self._forecast_v2(active, current_price, symbol)
        else:
            return self._forecast_v1(active, current_price, symbol)

    def _forecast_v1(self, signals, current_price, symbol) -> Forecast:
        """V1: weighted average consensus."""
        weights = self._normalize_weights(list(signals.keys()))
        direction, confidence, agreement = self._compute_consensus_v1(signals, weights)

        # Apply adaptive confidence adjustment
        confidence = self._adaptive_confidence(signals, direction, confidence)

        fp, pr, inv = self._compute_forecast_price(current_price, direction, confidence, signals)

        parts = agreement.split(" of ")
        agreeing, total = int(parts[0]), int(parts[1])
        agreement_met = (agreeing / total) >= AGREEMENT_THRESHOLD if total > 0 else False
        actionable = confidence >= MIN_CONFIDENCE and agreement_met

        return Forecast(
            symbol=symbol, forecast_price=fp, current_price=round(current_price, 2),
            direction=direction, time_horizon=TIME_HORIZON, confidence=round(confidence, 4),
            price_range=pr, invalidation_price=inv,
            specialist_agreement=agreement, specialists_used=list(signals.keys()),
            actionable=actionable, generated_at=datetime.now(timezone.utc).isoformat(),
            meta_model_version="v1_weighted_avg",
        )

    def _forecast_v2(self, signals, current_price, symbol) -> Forecast:
        """V2: LightGBM stacker prediction."""
        stacker = self.stackers[symbol]

        try:
            direction, confidence = stacker.predict_from_signals(signals)
        except Exception as e:
            logger.warning(f"{symbol} stacker failed, falling back to v1: {e}")
            return self._forecast_v1(signals, current_price, symbol)

        # Apply adaptive confidence adjustment
        confidence = self._adaptive_confidence(signals, direction, confidence)

        agreement = self._compute_agreement(signals, direction)
        fp, pr, inv = self._compute_forecast_price(current_price, direction, confidence, signals)

        parts = agreement.split(" of ")
        agreeing, total = int(parts[0]), int(parts[1])
        agreement_met = (agreeing / total) >= AGREEMENT_THRESHOLD if total > 0 else False
        actionable = confidence >= MIN_CONFIDENCE and agreement_met

        return Forecast(
            symbol=symbol, forecast_price=fp, current_price=round(current_price, 2),
            direction=direction, time_horizon=TIME_HORIZON, confidence=round(confidence, 4),
            price_range=pr, invalidation_price=inv,
            specialist_agreement=agreement, specialists_used=list(signals.keys()),
            actionable=actionable, generated_at=datetime.now(timezone.utc).isoformat(),
            meta_model_version="v2_stacker",
        )

    def _empty_forecast(self, symbol, cp):
        version = self.version
        return Forecast(
            symbol=symbol, forecast_price=round(cp, 2), current_price=round(cp, 2),
            direction=DIRECTION_SIDE, time_horizon=TIME_HORIZON, confidence=0.0,
            price_range=[round(cp*0.99, 2), round(cp*1.01, 2)],
            invalidation_price=round(cp*0.98, 2), specialist_agreement="0 of 0",
            specialists_used=[], actionable=False,
            generated_at=datetime.now(timezone.utc).isoformat(),
            meta_model_version=version,
        )