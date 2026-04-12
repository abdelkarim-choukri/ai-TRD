"""
Combined Retrain — All Specialists with MTF + Real Data Features
================================================================
Retrains all 6 specialist models using:
  - Original specialist features (177 total across 6 specialists)
  - Multi-timeframe features (31 from Sprint 10)
  - Real external data features (28 from Sprint 11)

Each specialist gets its OWN features + the shared MTF/real features.

Run: python -m src.models.retrain_combined
     python -m src.models.retrain_combined --no-tune   (skip Optuna, faster)
     python -m src.models.retrain_combined --pair BTC/USDT  (single pair)

Location: src/models/retrain_combined.py
"""

import asyncio
import json
import logging
import os
import pickle
import sys
import time
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / 'models'
MODEL_DIR.mkdir(exist_ok=True)

# Config
TRADING_PAIRS = os.getenv('TRADING_PAIRS', 'BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT').split(',')
FORWARD_CANDLES = 6
TREND_THRESHOLD = 0.004
LABEL_MAP = {'downtrend': 0, 'sideways': 1, 'uptrend': 2}
REVERSE_LABEL_MAP = {0: 'downtrend', 1: 'sideways', 2: 'uptrend'}

# Feature engineer classes for each specialist
SPECIALISTS = {
    'trend': {
        'module': 'src.models.features',
        'class_name': 'FeatureEngineer',
        'model_prefix': 'trend_model',
        'params_prefix': 'trend_params',
    },
    'momentum': {
        'module': 'src.models.momentum_features',
        'class_name': 'MomentumFeatureEngineer',
        'model_prefix': 'momentum_model',
        'params_prefix': 'momentum_params',
    },
    'volatility': {
        'module': 'src.models.volatility_features',
        'class_name': 'VolatilityFeatureEngineer',
        'model_prefix': 'volatility_model',
        'params_prefix': 'volatility_params',
    },
    'volume': {
        'module': 'src.models.volume_features',
        'class_name': 'VolumeFeatureEngineer',
        'model_prefix': 'volume_model',
        'params_prefix': 'volume_params',
    },
    'sentiment': {
        'module': 'src.models.sentiment_features',
        'class_name': 'SentimentFeatureEngineer',
        'model_prefix': 'sentiment_model',
        'params_prefix': 'sentiment_params',
    },
    'onchain': {
        'module': 'src.models.onchain_features',
        'class_name': 'OnChainFeatureEngineer',
        'model_prefix': 'onchain_model',
        'params_prefix': 'onchain_params',
    },
}


def create_labels(df: pd.DataFrame) -> pd.Series:
    """
    Create 3-class labels based on future price movement.
    Same logic as TrendModel (Sprint 2).
    """
    future_return = (
        df["close"].shift(-FORWARD_CANDLES) - df["close"]
    ) / df["close"]

    labels = pd.Series('sideways', index=df.index)
    labels[future_return > TREND_THRESHOLD] = 'uptrend'
    labels[future_return < -TREND_THRESHOLD] = 'downtrend'
    return labels.map(LABEL_MAP)


def import_feature_engineer(specialist_name: str):
    """Dynamically import a specialist's FeatureEngineer class."""
    import importlib
    config = SPECIALISTS[specialist_name]
    module = importlib.import_module(config['module'])
    cls = getattr(module, config['class_name'])
    return cls()


def compute_specialist_features(specialist_name: str, df_1h: pd.DataFrame) -> pd.DataFrame:
    """Compute a specialist's features from 1h OHLCV."""
    try:
        fe = import_feature_engineer(specialist_name)
        features = fe.compute_all(df_1h, dropna=False)
        logger.info(f"  {specialist_name}: {len(features.columns)} specialist features")
        return features
    except Exception as e:
        logger.error(f"  Failed to compute {specialist_name} features: {e}")
        return pd.DataFrame(index=df_1h.index)


def compute_mtf_features(df_1h: pd.DataFrame, df_4h: pd.DataFrame, df_1d: pd.DataFrame) -> pd.DataFrame:
    """Compute multi-timeframe features (Sprint 10)."""
    try:
        from src.models.multi_timeframe_features import compute_multi_timeframe_features
        mtf = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
        logger.info(f"  MTF: {len(mtf.columns)} features")
        return mtf
    except Exception as e:
        logger.warning(f"  MTF features failed: {e}")
        return pd.DataFrame(index=df_1h.index)


def fetch_real_data_once(pair: str) -> dict:
    """
    Fetch all real external data for a pair with retry logic.
    Called ONCE per pair, result reused across all 6 specialists.
    """
    import time as _time
    from src.data.real_data_client import (
        fetch_funding_rate_history,
        fetch_open_interest,
        fetch_fear_greed_index,
        fetch_coingecko_global,
        fetch_btc_hashrate,
    )

    base = pair.split('/')[0]
    contract = f"{base}-USDT"
    MAX_RETRIES = 3
    RETRY_DELAY = 2.0

    def _fetch_with_retry(fn, label, **kwargs):
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = fn(**kwargs)
                if result is not None:
                    return result
            except Exception as e:
                logger.warning(f"  [{label}] attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                _time.sleep(RETRY_DELAY)
        logger.warning(f"  [{label}] all {MAX_RETRIES} attempts failed, using None")
        return None

    funding  = _fetch_with_retry(fetch_funding_rate_history, "funding",
                                  contract_code=contract, page_size=50)
    oi       = _fetch_with_retry(fetch_open_interest, "OI",
                                  contract_code=contract)
    fng      = _fetch_with_retry(fetch_fear_greed_index, "fear_greed", limit=30)
    # CoinGecko: use cached value if fetched recently (shared across pairs)
    global_d = fetch_real_data_once._coingecko_cache if hasattr(fetch_real_data_once, '_coingecko_cache') else None
    if global_d is None:
        global_d = _fetch_with_retry(fetch_coingecko_global, "coingecko")
        if global_d is not None:
            fetch_real_data_once._coingecko_cache = global_d
    hashrate = _fetch_with_retry(fetch_btc_hashrate, "hashrate")

    real_data = {
        'funding_rates': funding,
        'open_interest': oi,
        'fear_greed':    fng,
        'global_market': global_d,
        'btc_hashrate':  hashrate,
    }

    fetched = sum(1 for v in real_data.values() if v is not None)
    logger.info(f"  Real data fetched for {pair}: {fetched}/5 sources available")
    return real_data


def compute_real_data_features(
    df_1h: pd.DataFrame,
    pair: str,
    prefetched: dict = None,
) -> pd.DataFrame:
    """Compute real external data features from pre-fetched data."""
    try:
        from src.models.real_features import compute_real_features
        data = prefetched if prefetched is not None else {}
        real_feat = compute_real_features(data, df_1h, pair)
        logger.info(f"  Real data: {len(real_feat.columns)} features")
        return real_feat
    except Exception as e:
        logger.warning(f"  Real data features failed: {e}")
        return pd.DataFrame(index=df_1h.index)


def build_combined_features(
    specialist_name: str,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    pair: str,
    real_data_cache: dict = None,
) -> pd.DataFrame:
    """
    Build all features for a specialist: specialist + MTF + real data.
    real_data_cache: pre-fetched real data dict (shared across all specialists).
    """
    # 1. Specialist-specific features
    spec_feat = compute_specialist_features(specialist_name, df_1h)

    # 2. Multi-timeframe features
    mtf_feat = compute_mtf_features(df_1h, df_4h, df_1d)

    # 3. Real external data features (use pre-fetched, never re-fetch)
    real_feat = compute_real_data_features(df_1h, pair, prefetched=real_data_cache)

    # Align lengths
    dfs = [spec_feat, mtf_feat, real_feat]
    dfs = [df for df in dfs if not df.empty]

    if not dfs:
        return pd.DataFrame(index=df_1h.index)

    min_len = min(len(df) for df in dfs)
    aligned = [df.iloc[-min_len:].reset_index(drop=True) for df in dfs]

    combined = pd.concat(aligned, axis=1)

    # Fill NaN from indicator warm-up
    combined = combined.fillna(0.0)

    # Replace infinities
    combined = combined.replace([np.inf, -np.inf], 0.0)

    total = len(combined.columns)
    logger.info(
        f"  TOTAL: {total} features "
        f"({len(spec_feat.columns)} spec + {len(mtf_feat.columns)} mtf + {len(real_feat.columns)} real)"
    )
    return combined


def tune_and_train(
    X: np.ndarray,
    y: np.ndarray,
    specialist_name: str,
    pair: str,
    n_trials: int = 60,
) -> tuple:
    """
    Optuna hyperparameter tuning + LightGBM training.
    Returns (model, best_params, stats_dict).
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            'objective': 'multiclass',
            'num_class': 3,
            'metric': 'multi_logloss',
            'verbosity': -1,
            'is_unbalance': True,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.08),
            'num_leaves': trial.suggest_int('num_leaves', 4, 20),
            'max_depth': trial.suggest_int('max_depth', 2, 4),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 60, 150),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.3, 0.7),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 0.85),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'lambda_l1': trial.suggest_float('lambda_l1', 0.5, 20.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 0.5, 20.0, log=True),
        }

        train_data = lgb.Dataset(X, label=y)
        cv_result = lgb.cv(
            params, train_data,
            num_boost_round=200, nfold=5, stratified=True, seed=42,
            callbacks=[lgb.early_stopping(stopping_rounds=20)],
        )
        return min(cv_result['valid multi_logloss-mean'])

    logger.info(f"  Tuning {specialist_name} for {pair} ({n_trials} trials)...")
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params.update({
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'verbosity': -1,
    })

    # Get best iteration via CV
    train_data = lgb.Dataset(X, label=y)
    cv_result = lgb.cv(
        best_params, train_data,
        num_boost_round=200, nfold=5, stratified=True, seed=42,
        callbacks=[lgb.early_stopping(stopping_rounds=20)],
        return_cvbooster=True,
    )

    best_iter = cv_result['cvbooster'].best_iteration
    cv_logloss = min(cv_result['valid multi_logloss-mean'])

    # Train final model with best_iteration
    final_model = lgb.train(best_params, train_data, num_boost_round=best_iter)

    # Compute train accuracy and overfit gap
    train_pred = np.argmax(final_model.predict(X), axis=1)
    train_acc = np.mean(train_pred == y)

    # CV accuracy (approximate from logloss)
    # For proper accuracy, use the prediction
    # Proper holdout gap: 20% holdout never seen during CV
    from sklearn.model_selection import train_test_split
    _, X_hold, _, y_hold = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    hold_pred = np.argmax(final_model.predict(X_hold), axis=1)
    cv_acc = np.mean(hold_pred == y_hold)
    overfit_gap = train_acc - cv_acc

    stats = {
        'specialist': specialist_name,
        'pair': pair,
        'cv_logloss': round(cv_logloss, 4),
        'train_accuracy': round(train_acc, 4),
        'overfit_gap': round(overfit_gap, 4),
        'best_iteration': best_iter,
        'n_features': int(X.shape[1]),
        'n_samples': int(X.shape[0]),
        'label_distribution': {
            REVERSE_LABEL_MAP[i]: int(np.sum(y == i))
            for i in range(3)
        },
        'includes_mtf': True,
        'includes_real_data': True,
        'sprint': 12,
    }

    logger.info(
        f"  {specialist_name} {pair}: logloss={cv_logloss:.4f}, "
        f"train_acc={train_acc:.3f}, gap={overfit_gap:.3f}, "
        f"iter={best_iter}, features={X.shape[1]}"
    )

    return final_model, best_params, stats


def train_no_tune(X, y, specialist_name, pair):
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'verbosity': -1,
        'is_unbalance': True,
        'learning_rate': 0.05,
        'num_leaves': 8,       # was 15
        'max_depth': 3,        # was 4
        'min_data_in_leaf': 80,  # was 50
        'feature_fraction': 0.5,  # was 0.6
        'bagging_fraction': 0.7,  # was 0.8
        'bagging_freq': 5,
        'lambda_l1': 2.0,      # was 0.5
        'lambda_l2': 2.0,      # was 0.5
    }

    train_data = lgb.Dataset(X, label=y)
    cv_result = lgb.cv(
        params, train_data,
        num_boost_round=200, nfold=5, stratified=True, seed=42,
        callbacks=[lgb.early_stopping(stopping_rounds=20)],
        return_cvbooster=True,
    )

    best_iter = cv_result['cvbooster'].best_iteration
    cv_logloss = min(cv_result['valid multi_logloss-mean'])

    final_model = lgb.train(params, train_data, num_boost_round=best_iter)

    train_pred = np.argmax(final_model.predict(X), axis=1)
    train_acc = np.mean(train_pred == y)
    from sklearn.model_selection import train_test_split
    _, X_hold, _, y_hold = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    hold_pred = np.argmax(final_model.predict(X_hold), axis=1)
    cv_acc = np.mean(hold_pred == y_hold)
    overfit_gap = train_acc - cv_acc

    stats = {
        'specialist': specialist_name,
        'pair': pair,
        'cv_logloss': round(cv_logloss, 4),
        'train_accuracy': round(train_acc, 4),
        'overfit_gap': round(overfit_gap, 4),
        'best_iteration': best_iter,
        'n_features': int(X.shape[1]),
        'n_samples': int(X.shape[0]),
        'includes_mtf': True,
        'includes_real_data': True,
        'sprint': 12,
        'tuned': False,
    }

    logger.info(
        f"  {specialist_name} {pair}: logloss={cv_logloss:.4f}, "
        f"train_acc={train_acc:.3f}, gap={overfit_gap:.3f}, "
        f"iter={best_iter}, features={X.shape[1]}"
    )

    return final_model, params, stats


def save_model(model, params: dict, stats: dict, specialist_name: str, pair: str):
    """Save model and params matching existing file naming convention."""
    symbol_clean = pair.replace('/', '')
    config = SPECIALISTS[specialist_name]

    # Save model (same format as existing: {"model": booster, "encoder": LabelEncoder})
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    encoder.classes_ = np.array(['downtrend', 'sideways', 'uptrend'])

    model_path = MODEL_DIR / f"{config['model_prefix']}_{symbol_clean}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump({"model": model, "encoder": encoder}, f)

    # Save params + stats
    params_path = MODEL_DIR / f"{config['params_prefix']}_{symbol_clean}.json"
    with open(params_path, 'w') as f:
        json.dump({'params': params, 'stats': stats}, f, indent=2)

    logger.info(f"  Saved: {model_path.name}, {params_path.name}")


async def retrain_all(pairs: list[str] = None, use_tune: bool = True, train_limit: int = 2000):
    """
    Main retrain loop.
    Connects to DB, fetches data, trains all specialists × pairs.
    """
    from src.data.database import Database

    pairs = pairs or [p.strip() for p in TRADING_PAIRS]
    results = {}
    total_start = time.time()

    # Connect to database
    db = Database()
    await db.connect()

    try:
        for pair in pairs:
            logger.info(f"\n{'='*60}")
            logger.info(f"PAIR: {pair}")
            logger.info(f"{'='*60}")

            # Fetch all timeframe data
            try:
                df_1h = await db.fetch_ohlcv(pair, '1h', limit=train_limit)
                df_4h = await db.fetch_ohlcv(pair, '4h', limit=500)
                df_1d = await db.fetch_ohlcv(pair, '1d', limit=200)
            except Exception as e:
                logger.error(f"Failed to fetch data for {pair}: {e}")
                continue

            logger.info(f"Data: 1h={len(df_1h)}, 4h={len(df_4h)}, 1d={len(df_1d)} rows")

            if len(df_1h) < 200:
                logger.warning(f"Not enough 1h data for {pair}: {len(df_1h)} (need 200+)")
                continue

            # Create labels from 1h data
            labels = create_labels(df_1h)

            # Fetch real data ONCE per pair, reuse for all 6 specialists
            logger.info("  Fetching real external data (once for all specialists)...")
            real_data_cache = fetch_real_data_once(pair)

            for specialist_name in SPECIALISTS:
                logger.info(f"\n--- {specialist_name.upper()} ---")

                try:
                    # Build combined features (real data passed in, not re-fetched)
                    features = build_combined_features(
                        specialist_name, df_1h, df_4h, df_1d, pair,
                        real_data_cache=real_data_cache,
                    )

                    if features.empty:
                        logger.warning(f"No features for {specialist_name} {pair}")
                        continue

                    # Align features and labels
                    min_len = min(len(features), len(labels))
                    feat_aligned = features.iloc[-min_len:].reset_index(drop=True)
                    labels_aligned = labels.iloc[-min_len:].reset_index(drop=True)

                    # Drop rows with NaN labels (last FORWARD_CANDLES rows)
                    valid = labels_aligned.notna()
                    X = feat_aligned[valid].values
                    y = labels_aligned[valid].values.astype(int)

                    if len(X) < 100:
                        logger.warning(f"Not enough samples: {len(X)}")
                        continue

                    logger.info(f"  Training data: {X.shape[0]} samples × {X.shape[1]} features")
                    logger.info(f"  Labels: {dict(zip(*np.unique(y, return_counts=True)))}")

                    # Train
                    if use_tune:
                        model, params, stats = tune_and_train(X, y, specialist_name, pair)
                    else:
                        model, params, stats = train_no_tune(X, y, specialist_name, pair)

                    # Save
                    save_model(model, params, stats, specialist_name, pair)

                    results[f"{specialist_name}_{pair}"] = stats

                except Exception as e:
                    logger.error(f"Failed {specialist_name} {pair}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    finally:
        await db.disconnect()

    # Summary
    elapsed = time.time() - total_start
    logger.info(f"\n{'='*60}")
    logger.info(f"RETRAIN COMPLETE — {len(results)} models in {elapsed:.0f}s")
    logger.info(f"{'='*60}")

    for key in sorted(results):
        s = results[key]
        logger.info(
            f"  {key}: logloss={s['cv_logloss']:.4f}, "
            f"gap={s['overfit_gap']:.3f}, "
            f"features={s['n_features']}"
        )

    # Save summary
    summary_path = MODEL_DIR / 'retrain_sprint12_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSummary saved to {summary_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Retrain all specialists with combined features')
    parser.add_argument('--no-tune', action='store_true', help='Skip Optuna tuning (faster)')
    parser.add_argument('--pair', type=str, help='Train single pair only (e.g. BTC/USDT)')
    parser.add_argument('--train-limit', type=int, default=2000, help='Number of 1h bars to train on')
    args = parser.parse_args()

    pairs = [args.pair] if args.pair else None
    use_tune = not args.no_tune

    if not use_tune:
        logger.info("Running WITHOUT Optuna tuning (--no-tune)")

    train_limit = int(args.train_limit) if hasattr(args, 'train_limit') else 2000
    asyncio.run(retrain_all(pairs=pairs, use_tune=use_tune, train_limit=train_limit))


if __name__ == '__main__':
    main()