"""
Sprint 12 Tests — Adaptive Confidence + Combined Retrain Readiness
===================================================================
Run: python -m pytest tests/models/test_sprint12.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.models.adaptive_confidence import (
    calculate_adaptive_confidence,
    _compute_conviction,
)


# Standard specialist config
SPECIALIST_WEIGHTS = {
    'trend': 0.25,
    'momentum': 0.20,
    'volatility': 0.20,
    'volume': 0.15,
    'sentiment': 0.10,
    'onchain': 0.10,
}


class TestAdaptiveConfidence:
    """Test calculate_adaptive_confidence()."""

    def test_returns_required_keys(self):
        signals = {
            'trend': {'direction': 'sideways', 'confidence': 0.556},
            'momentum': {'direction': 'sideways', 'confidence': 0.666},
        }
        result = calculate_adaptive_confidence(signals, 0.60, SPECIALIST_WEIGHTS)
        assert 'adjusted_confidence' in result
        assert 'conviction_score' in result
        assert 'confidence_method' in result
        assert 'agreement_detail' in result
        assert 'boost_applied' in result

    def test_full_agreement_gets_boost(self):
        signals = {
            'trend': {'direction': 'sideways', 'confidence': 0.556},
            'momentum': {'direction': 'sideways', 'confidence': 0.666},
            'volatility': {'direction': 'sideways', 'confidence': 0.728},
            'volume': {'direction': 'sideways', 'confidence': 0.540},
            'sentiment': {'direction': 'sideways', 'confidence': 0.585},
            'onchain': {'direction': 'sideways', 'confidence': 0.693},
        }
        result = calculate_adaptive_confidence(signals, 0.619, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] > 0.619
        assert result['boost_applied'] > 0

    def test_mixed_signals_no_full_bonus(self):
        signals = {
            'trend': {'direction': 'uptrend', 'confidence': 0.70},
            'momentum': {'direction': 'uptrend', 'confidence': 0.65},
            'volatility': {'direction': 'sideways', 'confidence': 0.60},
            'volume': {'direction': 'uptrend', 'confidence': 0.55},
            'sentiment': {'direction': 'downtrend', 'confidence': 0.50},
            'onchain': {'direction': 'uptrend', 'confidence': 0.60},
        }
        result = calculate_adaptive_confidence(signals, 0.60, SPECIALIST_WEIGHTS)
        assert 'full_agreement_bonus' not in result['confidence_method']

    def test_top_specialist_floor(self):
        signals = {
            'trend': {'direction': 'sideways', 'confidence': 0.556},
            'momentum': {'direction': 'sideways', 'confidence': 0.666},
            'volatility': {'direction': 'sideways', 'confidence': 0.780},
            'volume': {'direction': 'sideways', 'confidence': 0.540},
            'sentiment': {'direction': 'sideways', 'confidence': 0.585},
            'onchain': {'direction': 'sideways', 'confidence': 0.693},
        }
        result = calculate_adaptive_confidence(signals, 0.600, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] >= 0.700

    def test_confidence_capped_at_099(self):
        signals = {
            'trend': {'direction': 'uptrend', 'confidence': 0.99},
            'momentum': {'direction': 'uptrend', 'confidence': 0.99},
            'volatility': {'direction': 'uptrend', 'confidence': 0.99},
            'volume': {'direction': 'uptrend', 'confidence': 0.99},
            'sentiment': {'direction': 'uptrend', 'confidence': 0.99},
            'onchain': {'direction': 'uptrend', 'confidence': 0.99},
        }
        result = calculate_adaptive_confidence(signals, 0.99, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] <= 0.99

    def test_empty_signals(self):
        result = calculate_adaptive_confidence({}, 0.50, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] == 0.50
        assert result['conviction_score'] == 0.0

    def test_single_specialist(self):
        signals = {'trend': {'direction': 'uptrend', 'confidence': 0.75}}
        result = calculate_adaptive_confidence(signals, 0.75, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] >= 0.75


class TestConvictionScore:

    def test_unanimous_high_confidence(self):
        directions = ['uptrend'] * 6
        confidences = [0.85] * 6
        signals = {
            'trend': {'direction': 'uptrend', 'confidence': 0.85},
            'momentum': {'direction': 'uptrend', 'confidence': 0.85},
            'volatility': {'direction': 'uptrend', 'confidence': 0.85},
            'volume': {'direction': 'uptrend', 'confidence': 0.85},
            'sentiment': {'direction': 'uptrend', 'confidence': 0.85},
            'onchain': {'direction': 'uptrend', 'confidence': 0.85},
        }
        score = _compute_conviction(directions, confidences, SPECIALIST_WEIGHTS, signals)
        assert score > 0.8

    def test_split_directions_low_conviction(self):
        directions = ['uptrend', 'downtrend', 'sideways', 'uptrend', 'downtrend', 'sideways']
        confidences = [0.50] * 6
        signals = {
            'trend': {'direction': 'uptrend', 'confidence': 0.50},
            'momentum': {'direction': 'downtrend', 'confidence': 0.50},
            'volatility': {'direction': 'sideways', 'confidence': 0.50},
            'volume': {'direction': 'uptrend', 'confidence': 0.50},
            'sentiment': {'direction': 'downtrend', 'confidence': 0.50},
            'onchain': {'direction': 'sideways', 'confidence': 0.50},
        }
        score = _compute_conviction(directions, confidences, SPECIALIST_WEIGHTS, signals)
        assert score < 0.7

    def test_conviction_bounded_0_to_1(self):
        for _ in range(10):
            n = np.random.randint(1, 7)
            dirs = np.random.choice(['uptrend', 'downtrend', 'sideways'], n).tolist()
            confs = np.random.uniform(0.3, 0.9, n).tolist()
            names = [f'spec_{i}' for i in range(n)]
            signals = {names[i]: {'direction': dirs[i], 'confidence': confs[i]} for i in range(n)}
            weights = {names[i]: 1.0 / n for i in range(n)}
            score = _compute_conviction(dirs, confs, weights, signals)
            assert 0.0 <= score <= 1.0


class TestBTCSprintSignals:
    """Test with actual BTC signal values from Sprint 9."""

    def test_btc_sprint9_signals(self):
        signals = {
            'trend': {'direction': 'sideways', 'confidence': 0.556},
            'momentum': {'direction': 'sideways', 'confidence': 0.666},
            'volatility': {'direction': 'sideways', 'confidence': 0.728},
            'volume': {'direction': 'sideways', 'confidence': 0.540},
            'sentiment': {'direction': 'sideways', 'confidence': 0.585},
            'onchain': {'direction': 'sideways', 'confidence': 0.693},
        }
        result = calculate_adaptive_confidence(signals, 0.619, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] > 0.619
        assert result['conviction_score'] > 0.5
        assert '6/6' in result['agreement_detail']

    def test_eth_sprint9_signals(self):
        signals = {
            'trend': {'direction': 'sideways', 'confidence': 0.455},
            'momentum': {'direction': 'sideways', 'confidence': 0.465},
            'volatility': {'direction': 'sideways', 'confidence': 0.573},
            'volume': {'direction': 'sideways', 'confidence': 0.506},
            'sentiment': {'direction': 'sideways', 'confidence': 0.489},
            'onchain': {'direction': 'sideways', 'confidence': 0.528},
        }
        result = calculate_adaptive_confidence(signals, 0.495, SPECIALIST_WEIGHTS)
        assert result['adjusted_confidence'] > 0.495
        assert result['adjusted_confidence'] < 0.70


class TestImportIntegration:
    """Verify all Sprint 10-12 modules import correctly."""

    def test_import_adaptive_confidence(self):
        from src.models.adaptive_confidence import calculate_adaptive_confidence
        assert callable(calculate_adaptive_confidence)

    def test_import_mtf_features(self):
        from src.models.multi_timeframe_features import compute_multi_timeframe_features
        assert callable(compute_multi_timeframe_features)

    def test_import_real_features(self):
        from src.models.real_features import compute_real_features, get_feature_names
        assert callable(compute_real_features)
        names = get_feature_names()
        assert len(names) == 28

    def test_import_real_data_client(self):
        from src.data.real_data_client import (
            fetch_funding_rate_history,
            fetch_open_interest,
            fetch_fear_greed_index,
            fetch_global_market_data,
            fetch_btc_hashrate,
        )
        assert callable(fetch_funding_rate_history)

    def test_import_mtf_loader(self):
        from src.models.mtf_loader import load_mtf_features_sync
        assert callable(load_mtf_features_sync)
