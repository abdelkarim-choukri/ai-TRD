"""
Adaptive Confidence Scoring — Sprint 12
========================================
Recalibrates the Meta-Model's confidence output based on
specialist agreement patterns. When all specialists agree,
confidence gets boosted. When top specialists exceed the
actionable threshold individually, uses that as a floor.

Fits into: src/models/ alongside meta_model.py
Called by: meta_model.py's generate_forecast() after computing base confidence
Controlled by: USE_ADAPTIVE_CONFIDENCE=true in .env
"""

import logging
import os
import numpy as np

from typing import Any

logger = logging.getLogger(__name__)

# Load config from .env
USE_ADAPTIVE_CONFIDENCE = os.getenv('USE_ADAPTIVE_CONFIDENCE', 'true').lower() == 'true'
AGREEMENT_BONUS = float(os.getenv('ADAPTIVE_AGREEMENT_BONUS', '0.05'))
TOP_SPECIALIST_FLOOR_FACTOR = float(os.getenv('ADAPTIVE_TOP_FLOOR_FACTOR', '0.90'))
MIN_CONFIDENCE_THRESHOLD = float(os.getenv('MIN_CONFIDENCE_THRESHOLD', '0.70'))


def calculate_adaptive_confidence(
    specialist_signals: dict[str, dict[str, Any]],
    base_confidence: float,
    specialist_weights: dict[str, float]
) -> dict[str, Any]:
    """
    Recalibrate confidence based on specialist agreement patterns.

    Args:
        specialist_signals: Dict of specialist_name -> {'direction': str, 'confidence': float}
            Example: {'trend': {'direction': 'sideways', 'confidence': 0.556}, ...}
        base_confidence: The weighted-average confidence from v1 or v2 meta-model.
        specialist_weights: Dict of specialist_name -> weight (should sum to 1.0)

    Returns:
        Dict with:
            - 'adjusted_confidence': float — the recalibrated confidence
            - 'conviction_score': float — how strongly specialists agree (0.0 to 1.0)
            - 'confidence_method': str — which method was used
            - 'agreement_detail': str — human-readable agreement info
            - 'boost_applied': float — how much confidence was boosted
    """
    if not USE_ADAPTIVE_CONFIDENCE:
        return {
            'adjusted_confidence': base_confidence,
            'conviction_score': 0.0,
            'confidence_method': 'v1_weighted_avg',
            'agreement_detail': 'adaptive disabled',
            'boost_applied': 0.0,
        }

    try:
        directions = []
        confidences = []
        weighted_confidences = []
        specialist_names = []

        for name, signal in specialist_signals.items():
            direction = signal.get('direction', 'sideways')
            confidence = signal.get('confidence', 0.0)
            weight = specialist_weights.get(name, 1.0 / len(specialist_signals))

            directions.append(direction)
            confidences.append(confidence)
            weighted_confidences.append(confidence * weight)
            specialist_names.append(name)

        n_total = len(directions)
        if n_total == 0:
            return {
                'adjusted_confidence': base_confidence,
                'conviction_score': 0.0,
                'confidence_method': 'fallback_no_signals',
                'agreement_detail': 'no specialist signals',
                'boost_applied': 0.0,
            }

        # --- Count direction agreement ---
        direction_counts: dict[str, int] = {}
        for d in directions:
            direction_counts[d] = direction_counts.get(d, 0) + 1

        majority_direction = max(direction_counts, key=direction_counts.get)
        n_agreeing = direction_counts[majority_direction]
        agreement_ratio = n_agreeing / n_total

        # --- Conviction score ---
        conviction_score = _compute_conviction(
            directions, confidences, specialist_weights, specialist_signals
        )

        # --- Top specialist confidence ---
        top_confidence = max(confidences)
        top_specialist_idx = confidences.index(top_confidence)
        top_specialist_name = specialist_names[top_specialist_idx]

        # --- Apply adaptive adjustments ---
        adjusted = base_confidence
        method = 'base'
        boost = 0.0

        # Rule 1: Full agreement bonus
        if n_agreeing == n_total:
            bonus = AGREEMENT_BONUS * agreement_ratio
            adjusted = base_confidence + bonus
            boost += bonus
            method += '+full_agreement_bonus'

        elif n_agreeing >= (n_total * 0.8):
            bonus = AGREEMENT_BONUS * agreement_ratio * 0.5
            adjusted = base_confidence + bonus
            boost += bonus
            method += '+partial_agreement_bonus'

        # Rule 2: Top specialist floor
        top_direction = specialist_signals[specialist_names[top_specialist_idx]].get('direction', '')
        if (top_confidence >= MIN_CONFIDENCE_THRESHOLD and
                top_direction == majority_direction and
                n_agreeing >= (n_total * 0.5)):
            floor = top_confidence * TOP_SPECIALIST_FLOOR_FACTOR
            if floor > adjusted:
                extra_boost = floor - adjusted
                adjusted = floor
                boost += extra_boost
                method += '+top_floor'

        # Cap at 0.99
        adjusted = min(adjusted, 0.99)

        agreement_detail = (
            f"{n_agreeing}/{n_total} {majority_direction} | "
            f"top={top_specialist_name} {top_confidence:.3f} | "
            f"conviction={conviction_score:.3f}"
        )

        logger.info(
            f"Adaptive confidence: base={base_confidence:.3f} → adjusted={adjusted:.3f} "
            f"(boost +{boost:.3f}), {agreement_detail}"
        )

        return {
            'adjusted_confidence': round(adjusted, 4),
            'conviction_score': round(conviction_score, 4),
            'confidence_method': method,
            'agreement_detail': agreement_detail,
            'boost_applied': round(boost, 4),
        }

    except Exception as e:
        logger.error(f"Adaptive confidence error: {e}, falling back to base")
        return {
            'adjusted_confidence': base_confidence,
            'conviction_score': 0.0,
            'confidence_method': 'fallback_error',
            'agreement_detail': str(e),
            'boost_applied': 0.0,
        }


def _compute_conviction(
    directions: list[str],
    confidences: list[float],
    specialist_weights: dict[str, float],
    specialist_signals: dict[str, dict[str, Any]]
) -> float:
    """
    Compute conviction score: how strongly the ensemble agrees.
    Returns: 0.0 (total disagreement) to 1.0 (unanimous high-confidence agreement)
    """
    n_total = len(directions)
    if n_total == 0:
        return 0.0

    # Direction agreement component (weighted)
    direction_counts: dict[str, float] = {}
    for name, signal in specialist_signals.items():
        d = signal.get('direction', 'sideways')
        w = specialist_weights.get(name, 1.0 / n_total)
        direction_counts[d] = direction_counts.get(d, 0) + w

    max_weight = max(direction_counts.values())
    direction_component = max_weight

    # Confidence spread component
    conf_array = np.array(confidences)
    conf_spread = conf_array.std() if len(conf_array) > 1 else 0.0
    spread_component = max(0.0, 1.0 - conf_spread * 5.0)

    # Average confidence level
    avg_conf = np.mean(conf_array)
    level_component = min(1.0, avg_conf / MIN_CONFIDENCE_THRESHOLD)

    conviction = (
        direction_component * 0.5 +
        spread_component * 0.25 +
        level_component * 0.25
    )

    return float(np.clip(conviction, 0.0, 1.0))
