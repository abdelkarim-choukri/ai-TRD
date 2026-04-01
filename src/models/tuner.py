"""
tuner.py — Models Layer
Day 11: Hyperparameter tuning for the Trend Model using Optuna.
Searches LightGBM parameter space with TimeSeriesSplit cross-validation.
Saves best parameters per pair, then retrains the final model.
Location: src/models/tuner.py

Usage:
    cd ~/crypto-trading-ai
    python -m src.models.tuner

What it does:
    1. For each trading pair, runs N Optuna trials
    2. Each trial picks a set of LightGBM hyperparameters
    3. Evaluates using 5-fold TimeSeriesSplit (same as trend_model.py)
    4. Tracks best CV accuracy across all trials
    5. Retrains final model with best params + avg best iteration
    6. Saves tuned model + best params to disk
"""

import logging
import asyncio
import os
import sys
import json
import pickle
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.features import FeatureEngineer
from src.models.trend_model import create_labels, TrendModel, FORWARD_CANDLES
from src.data.database import Database

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
MODEL_DIR    = "E:\\crypto-trading-ai\\models"
N_TRIALS     = 60       # trials per pair — takes ~2-3 min per pair
N_CV_SPLITS  = 5
EARLY_STOP   = 20


def prepare_data(df: pd.DataFrame) -> tuple:
    """
    Shared data prep — same logic as TrendModel.train().
    Returns (X, y_encoded, encoder, feature_names).
    """
    fe = FeatureEngineer()
    feature_names = fe.get_feature_names()

    df_feat = fe.compute_all(df, dropna=True)
    labels  = create_labels(df_feat)

    df_feat = df_feat.iloc[:-FORWARD_CANDLES]
    labels  = labels.iloc[:-FORWARD_CANDLES]

    valid   = labels.notna()
    df_feat = df_feat[valid]
    labels  = labels[valid]

    X = df_feat[feature_names].values
    y = labels.values

    encoder   = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return X, y_encoded, encoder, feature_names


def create_objective(X: np.ndarray, y: np.ndarray):
    """
    Returns an Optuna objective function that evaluates
    LightGBM params using TimeSeriesSplit CV accuracy.
    """

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective":         "multiclass",
            "num_class":         3,
            "metric":            "multi_logloss",
            "verbose":           -1,
            "n_jobs":            -1,

            # ── Search space ──────────────────────────────
            "learning_rate":     trial.suggest_float(
                "learning_rate", 0.01, 0.1, log=True
            ),
            "num_leaves":        trial.suggest_int(
                "num_leaves", 4, 31
            ),
            "max_depth":         trial.suggest_int(
                "max_depth", 2, 6
            ),
            "min_data_in_leaf":  trial.suggest_int(
                "min_data_in_leaf", 30, 150
            ),
            "feature_fraction":  trial.suggest_float(
                "feature_fraction", 0.3, 0.8
            ),
            "bagging_fraction":  trial.suggest_float(
                "bagging_fraction", 0.4, 0.8
            ),
            "bagging_freq":      trial.suggest_int(
                "bagging_freq", 1, 10
            ),
            "lambda_l1":         trial.suggest_float(
                "lambda_l1", 0.01, 2.0, log=True
            ),
            "lambda_l2":         trial.suggest_float(
                "lambda_l2", 0.01, 2.0, log=True
            ),
            "min_gain_to_split": trial.suggest_float(
                "min_gain_to_split", 0.001, 0.1, log=True
            ),
        }

        tscv        = TimeSeriesSplit(n_splits=N_CV_SPLITS)
        fold_scores = []

        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            train_data = lgb.Dataset(X_train, label=y_train)
            val_data   = lgb.Dataset(
                X_val, label=y_val, reference=train_data
            )

            booster = lgb.train(
                params,
                train_data,
                num_boost_round=300,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=EARLY_STOP, verbose=False
                    ),
                    lgb.log_evaluation(period=-1),
                ],
            )

            preds = np.argmax(booster.predict(X_val), axis=1)
            fold_scores.append(accuracy_score(y_val, preds))

        return float(np.mean(fold_scores))

    return objective


def retrain_with_best_params(
    X: np.ndarray,
    y: np.ndarray,
    best_params: dict,
    encoder: LabelEncoder,
    feature_names: list,
) -> tuple:
    """
    Retrains the model with tuned params.
    Uses avg best_iteration from CV (same fix as trend_model v2).
    Returns (model, metrics_dict).
    """
    params = {
        "objective":   "multiclass",
        "num_class":   3,
        "metric":      "multi_logloss",
        "verbose":     -1,
        "n_jobs":      -1,
        **best_params,
    }

    tscv            = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    fold_scores     = []
    best_iterations = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data   = lgb.Dataset(
            X_val, label=y_val, reference=train_data
        )

        booster = lgb.train(
            params,
            train_data,
            num_boost_round=300,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=EARLY_STOP, verbose=False
                ),
                lgb.log_evaluation(period=-1),
            ],
        )

        preds = np.argmax(booster.predict(X_val), axis=1)
        acc   = accuracy_score(y_val, preds)
        fold_scores.append(acc)
        best_iterations.append(booster.best_iteration)
        logger.info(
            f"  Retrain fold {fold+1}/{N_CV_SPLITS} "
            f"accuracy: {acc:.4f} (iter={booster.best_iteration})"
        )

    mean_cv     = float(np.mean(fold_scores))
    avg_best_it = int(np.mean(best_iterations))

    # Final model with avg best iteration
    full_data = lgb.Dataset(X, label=y)
    model     = lgb.train(
        params,
        full_data,
        num_boost_round=avg_best_it,
        callbacks=[lgb.log_evaluation(period=-1)],
    )

    y_pred    = np.argmax(model.predict(X), axis=1)
    final_acc = float(accuracy_score(y, y_pred))

    metrics = {
        "cv_accuracy":        mean_cv,
        "final_accuracy":     final_acc,
        "overfit_gap":        final_acc - mean_cv,
        "fold_scores":        fold_scores,
        "best_iterations":    best_iterations,
        "avg_best_iteration": avg_best_it,
    }

    return model, metrics


def save_tuned_model(
    model: lgb.Booster,
    encoder: LabelEncoder,
    best_params: dict,
    metrics: dict,
    symbol: str,
) -> None:
    """Saves tuned model, encoder, params, and metrics."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save model + encoder (same format as TrendModel.save)
    model_path = os.path.join(
        MODEL_DIR,
        f"trend_model_{symbol.replace('/', '')}.pkl"
    )
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "encoder": encoder}, f)

    # Save best params separately for reference
    params_path = os.path.join(
        MODEL_DIR,
        f"trend_params_{symbol.replace('/', '')}.json"
    )
    with open(params_path, "w") as f:
        json.dump(
            {"best_params": best_params, "metrics": {
                k: v for k, v in metrics.items()
                if k not in ("fold_scores", "best_iterations")
            }},
            f, indent=2,
        )

    logger.info(f"Tuned model saved to {model_path}")
    logger.info(f"Best params saved to {params_path}")


async def tune_pair(db: Database, pair: str) -> dict:
    """
    Full tuning pipeline for one trading pair.
    Returns summary dict.
    """
    print(f"\n{'='*60}")
    print(f"  Tuning {pair}  ({N_TRIALS} trials)")
    print(f"{'='*60}")

    df = await db.fetch_ohlcv(pair, "1h", limit=2000)
    X, y, encoder, feature_names = prepare_data(df)

    logger.info(f"Data: {len(X)} samples, {X.shape[1]} features")

    # ── Optuna search ─────────────────────────────────────────
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        study_name=f"trend_{pair.replace('/', '')}",
    )

    objective = create_objective(X, y)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    best_params = study.best_params
    best_cv     = study.best_value

    print(f"\n  Optuna best CV accuracy: {best_cv:.4f}")
    print(f"  Best params:")
    for k, v in best_params.items():
        if isinstance(v, float):
            print(f"    {k:25s} {v:.4f}")
        else:
            print(f"    {k:25s} {v}")

    # ── Retrain with best params ──────────────────────────────
    print(f"\n  Retraining final model with best params...")
    model, metrics = retrain_with_best_params(
        X, y, best_params, encoder, feature_names
    )

    save_tuned_model(model, encoder, best_params, metrics, pair)

    gap_status = "✅ OK" if metrics["overfit_gap"] < 0.10 else "⚠️  High"
    print(f"\n  Final Results:")
    print(f"    CV Accuracy:    {metrics['cv_accuracy']:.4f}")
    print(f"    Final Accuracy: {metrics['final_accuracy']:.4f}")
    print(f"    Overfit Gap:    {metrics['overfit_gap']:.4f}  {gap_status}")
    print(f"    Avg Best Iter:  {metrics['avg_best_iteration']}")

    return {
        "pair":        pair,
        "before_cv":   None,  # filled in main()
        "tuned_cv":    metrics["cv_accuracy"],
        "final":       metrics["final_accuracy"],
        "gap":         metrics["overfit_gap"],
        "avg_iter":    metrics["avg_best_iteration"],
        "best_params": best_params,
    }


async def main() -> None:
    """
    Day 11 — Hyperparameter tuning for all 4 pairs.
    Compares tuned CV accuracy vs Day 10 v2 baseline.
    """
    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    # Day 10 v2 baselines (from your last run)
    baselines = {
        "BTC/USDT": 0.5291,
        "ETH/USDT": 0.4361,
        "SOL/USDT": 0.3833,
        "BNB/USDT": 0.5378,
    }

    db = Database()
    await db.connect()

    pairs   = list(baselines.keys())
    results = []

    for pair in pairs:
        summary = await tune_pair(db, pair)
        summary["before_cv"] = baselines[pair]
        results.append(summary)

    # ── Summary table ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  DAY 11 SUMMARY — Hyperparameter Tuning")
    print(f"{'='*60}")
    print(
        f"  {'Pair':<12} {'Before':>8} {'Tuned':>8} "
        f"{'Δ':>7} {'Gap':>8} {'Iters':>6} {'Status':>10}"
    )
    print(f"  {'-'*65}")
    for r in results:
        delta  = r["tuned_cv"] - r["before_cv"]
        status = "✅ OK" if r["gap"] < 0.10 else "⚠️  Overfit"
        print(
            f"  {r['pair']:<12} "
            f"{r['before_cv']:>8.4f} "
            f"{r['tuned_cv']:>8.4f} "
            f"{delta:>+7.4f} "
            f"{r['gap']:>8.4f} "
            f"{r['avg_iter']:>6} "
            f"{status:>10}"
        )

    print(f"\n  Tuned params saved to {MODEL_DIR}/trend_params_*.json")
    print("✅ Day 11 complete — hyperparameter tuning done")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())