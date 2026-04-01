"""
momentum_model.py — Models Layer
Specialist Model #2: Momentum Model.
Classifies momentum state as bullish, bearish, or neutral.
Uses LightGBM trained on momentum-specific features (RSI, Stochastic, etc).
Outputs: direction + confidence + key oscillator values.
Location: src/models/momentum_model.py

Design:
  - Uses MomentumFeatureEngineer (30 features, distinct from Trend's 41)
  - Same 3-class forward-looking labels as Trend Model
  - Same best-iteration fix from Sprint 2 to prevent overfitting
  - Includes Optuna tuning (60 trials per pair)
  - Stores signals as signal:momentum:{pair} in Redis

Usage:
    cd ~/crypto-trading-ai

    # Train + tune all pairs:
    python -m src.models.momentum_model

    # Train without tuning (faster, for testing):
    python -m src.models.momentum_model --no-tune
"""

import logging
import asyncio
import os
import sys
import pickle
import json
from typing import Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.momentum_features import MomentumFeatureEngineer
from src.data.database import Database

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────
MODEL_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")
LABEL_UP        = "uptrend"
LABEL_DOWN      = "downtrend"
LABEL_SIDE      = "sideways"
FORWARD_CANDLES = 6
TREND_THRESHOLD = 0.008
N_CV_SPLITS     = 5
EARLY_STOP      = 20
N_TRIALS        = 60


@dataclass
class MomentumSignal:
    """
    Structured output from the Momentum Model.
    Passed to the Meta-Model for aggregation.
    """
    symbol:             str
    direction:          str      # 'uptrend', 'downtrend', 'sideways'
    confidence:         float    # 0.0 to 1.0
    rsi:                float    # RSI(14) value
    stochastic_k:       float    # Stochastic %K
    stochastic_d:       float    # Stochastic %D
    cci:                float    # CCI(20)
    momentum_strength:  float    # oscillator consensus score (-1 to +1)
    invalidation_price: float    # price that proves signal wrong


def create_labels(df: pd.DataFrame) -> pd.Series:
    """
    Same forward-looking labels as Trend Model.
    Both specialists predict the same outcome from different perspectives.
    """
    future_return = (
        df["close"].shift(-FORWARD_CANDLES) - df["close"]
    ) / df["close"]

    labels = pd.Series(LABEL_SIDE, index=df.index)
    labels[future_return >  TREND_THRESHOLD] = LABEL_UP
    labels[future_return < -TREND_THRESHOLD] = LABEL_DOWN

    counts = labels.value_counts()
    logger.info(f"Label distribution: {counts.to_dict()}")
    return labels


class MomentumModel:
    """
    LightGBM classifier predicting momentum direction.
    Uses oscillator and rate-of-change features instead of trend features.
    """

    def __init__(self) -> None:
        self.model:   Optional[lgb.Booster]  = None
        self.encoder: Optional[LabelEncoder] = None
        self.feature_engineer = MomentumFeatureEngineer()
        self.feature_names    = self.feature_engineer.get_feature_names()
        self.best_params:     Optional[dict]  = None
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _prepare_data(self, df: pd.DataFrame) -> tuple:
        """Shared data prep for training and tuning."""
        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        labels  = create_labels(df_feat)

        df_feat = df_feat.iloc[:-FORWARD_CANDLES]
        labels  = labels.iloc[:-FORWARD_CANDLES]

        valid   = labels.notna()
        df_feat = df_feat[valid]
        labels  = labels[valid]

        X = df_feat[self.feature_names].values
        y = labels.values

        self.encoder = LabelEncoder()
        y_encoded    = self.encoder.fit_transform(y)

        return X, y_encoded, df_feat

    def tune(self, df: pd.DataFrame) -> dict:
        """
        Runs Optuna hyperparameter search.
        Returns best params dict.
        """
        logger.info("Starting Momentum Model tuning...")

        X, y, _ = self._prepare_data(df)
        logger.info(f"Tuning on {len(X)} samples, {X.shape[1]} features")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective":         "multiclass",
                "num_class":         3,
                "metric":            "multi_logloss",
                "verbose":           -1,
                "n_jobs":            -1,
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 4, 31),
                "max_depth":         trial.suggest_int("max_depth", 2, 6),
                "min_data_in_leaf":  trial.suggest_int("min_data_in_leaf", 30, 150),
                "feature_fraction":  trial.suggest_float("feature_fraction", 0.3, 0.8),
                "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.4, 0.8),
                "bagging_freq":      trial.suggest_int("bagging_freq", 1, 10),
                "lambda_l1":         trial.suggest_float("lambda_l1", 0.01, 2.0, log=True),
                "lambda_l2":         trial.suggest_float("lambda_l2", 0.01, 2.0, log=True),
                "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.001, 0.1, log=True),
            }

            tscv        = TimeSeriesSplit(n_splits=N_CV_SPLITS)
            fold_scores = []

            for train_idx, val_idx in tscv.split(X):
                train_data = lgb.Dataset(X[train_idx], label=y[train_idx])
                val_data   = lgb.Dataset(X[val_idx], label=y[val_idx], reference=train_data)

                booster = lgb.train(
                    params, train_data,
                    num_boost_round=300,
                    valid_sets=[val_data],
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=EARLY_STOP, verbose=False),
                        lgb.log_evaluation(period=-1),
                    ],
                )
                preds = np.argmax(booster.predict(X[val_idx]), axis=1)
                fold_scores.append(accuracy_score(y[val_idx], preds))

            return float(np.mean(fold_scores))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

        self.best_params = study.best_params
        logger.info(f"Best CV accuracy: {study.best_value:.4f}")
        return self.best_params

    def train(self, df: pd.DataFrame, params: Optional[dict] = None) -> dict:
        """
        Trains with TimeSeriesSplit CV + best-iteration fix.
        Uses tuned params if available, otherwise default conservative params.
        """
        logger.info("Starting Momentum Model training...")

        X, y, _ = self._prepare_data(df)
        logger.info(f"Training on {len(X)} samples, {X.shape[1]} features")
        logger.info(f"Classes: {list(self.encoder.classes_)}")

        # Use provided params, tuned params, or defaults
        if params:
            lgb_params = params
        elif self.best_params:
            lgb_params = self.best_params
        else:
            lgb_params = {
                "learning_rate": 0.03, "num_leaves": 10, "max_depth": 3,
                "min_data_in_leaf": 80, "feature_fraction": 0.5,
                "bagging_fraction": 0.6, "bagging_freq": 5,
                "lambda_l1": 0.5, "lambda_l2": 0.5, "min_gain_to_split": 0.05,
            }

        full_params = {
            "objective": "multiclass", "num_class": 3,
            "metric": "multi_logloss", "verbose": -1, "n_jobs": -1,
            **lgb_params,
        }

        tscv            = TimeSeriesSplit(n_splits=N_CV_SPLITS)
        fold_scores     = []
        best_iterations = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            train_data = lgb.Dataset(X[train_idx], label=y[train_idx])
            val_data   = lgb.Dataset(X[val_idx], label=y[val_idx], reference=train_data)

            booster = lgb.train(
                full_params, train_data,
                num_boost_round=300,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=EARLY_STOP, verbose=False),
                    lgb.log_evaluation(period=-1),
                ],
            )

            preds = np.argmax(booster.predict(X[val_idx]), axis=1)
            acc   = accuracy_score(y[val_idx], preds)
            fold_scores.append(acc)
            best_iterations.append(booster.best_iteration)
            logger.info(f"Fold {fold+1}/{N_CV_SPLITS} accuracy: {acc:.4f} (iter={booster.best_iteration})")

        mean_cv     = float(np.mean(fold_scores))
        avg_best_it = int(np.mean(best_iterations))

        logger.info(f"Mean CV accuracy: {mean_cv:.4f}")
        logger.info(f"Best iterations: {best_iterations} → avg={avg_best_it}")

        # Final model with avg best iteration
        full_data  = lgb.Dataset(X, label=y)
        self.model = lgb.train(
            full_params, full_data,
            num_boost_round=avg_best_it,
            callbacks=[lgb.log_evaluation(period=-1)],
        )

        y_pred    = np.argmax(self.model.predict(X), axis=1)
        final_acc = float(accuracy_score(y, y_pred))
        gap       = final_acc - mean_cv

        report = classification_report(
            y, y_pred, target_names=self.encoder.classes_,
            output_dict=True, zero_division=0,
        )

        if gap > 0.10:
            logger.warning(f"Overfit gap: {gap:.3f} (final={final_acc:.3f}, cv={mean_cv:.3f})")
        else:
            logger.info(f"✅ Overfit gap: {gap:.3f} (final={final_acc:.3f}, cv={mean_cv:.3f})")

        return {
            "cv_accuracy":        mean_cv,
            "final_accuracy":     final_acc,
            "overfit_gap":        gap,
            "fold_scores":        fold_scores,
            "best_iterations":    best_iterations,
            "avg_best_iteration": avg_best_it,
            "report":             report,
        }

    def predict(self, df: pd.DataFrame) -> MomentumSignal:
        """Generates a momentum signal from the latest candle."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        if len(df_feat) == 0:
            raise ValueError("Not enough data after feature computation")

        latest = df_feat.iloc[-1]
        X      = latest[self.feature_names].values.reshape(1, -1)
        proba  = self.model.predict(X)[0]

        pred_class = self.encoder.classes_[np.argmax(proba)]
        confidence = float(np.max(proba))

        price = float(latest["close"])
        # Use ATR-based invalidation
        atr_proxy = price * 0.01  # 1% as proxy if ATR not in features

        if pred_class == LABEL_UP:
            invalidation = price - (2 * atr_proxy)
        elif pred_class == LABEL_DOWN:
            invalidation = price + (2 * atr_proxy)
        else:
            invalidation = price - (1.5 * atr_proxy)

        return MomentumSignal(
            symbol=             "UNKNOWN",
            direction=          pred_class,
            confidence=         confidence,
            rsi=                float(latest["rsi_14"]),
            stochastic_k=       float(latest["stoch_k"]),
            stochastic_d=       float(latest["stoch_d"]),
            cci=                float(latest["cci_20"]),
            momentum_strength=  float(latest["oscillator_consensus"]),
            invalidation_price= round(invalidation, 2),
        )

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        importance = self.model.feature_importance(importance_type="gain")
        return pd.DataFrame({
            "feature": self.feature_names, "importance": importance,
        }).sort_values("importance", ascending=False)

    def save(self, symbol: str) -> str:
        path = os.path.join(MODEL_DIR, f"momentum_model_{symbol.replace('/', '')}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "encoder": self.encoder, "params": self.best_params}, f)
        logger.info(f"Momentum model saved to {path}")
        return path

    def load(self, symbol: str) -> None:
        path = os.path.join(MODEL_DIR, f"momentum_model_{symbol.replace('/', '')}.pkl")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model       = data["model"]
        self.encoder     = data["encoder"]
        self.best_params = data.get("params")
        logger.info(f"Momentum model loaded from {path}")


# ── Baselines from Trend Model (Sprint 2) ─────────────────────
TREND_BASELINES = {
    "BTC/USDT": 0.5358,
    "ETH/USDT": 0.4789,
    "SOL/USDT": 0.4167,
    "BNB/USDT": 0.5485,
}


async def main() -> None:
    """
    Sprint 5 — Train + tune Momentum Model for all 4 pairs.
    """
    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    do_tune = "--no-tune" not in sys.argv

    db = Database()
    await db.connect()

    pairs   = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
    results = []

    for pair in pairs:
        print(f"\n{'='*60}")
        print(f"  {'Tuning + Training' if do_tune else 'Training'} Momentum Model: {pair}")
        print(f"{'='*60}")

        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = MomentumModel()

        # Optuna tuning
        if do_tune:
            best_params = model.tune(df)
            print(f"\n  Best params:")
            for k, v in best_params.items():
                print(f"    {k:25s} {v:.4f}" if isinstance(v, float) else f"    {k:25s} {v}")

        # Train with best (or default) params
        metrics = model.train(df)
        model.save(pair)

        # Save params
        if model.best_params:
            params_path = os.path.join(MODEL_DIR, f"momentum_params_{pair.replace('/', '')}.json")
            with open(params_path, "w") as f:
                json.dump({"best_params": model.best_params, "cv_accuracy": metrics["cv_accuracy"]}, f, indent=2)

        results.append({
            "pair":     pair,
            "cv":       metrics["cv_accuracy"],
            "final":    metrics["final_accuracy"],
            "gap":      metrics["overfit_gap"],
            "avg_iter": metrics["avg_best_iteration"],
        })

        gap_status = "✅ OK" if metrics["overfit_gap"] < 0.10 else "⚠️  High"
        print(f"\n  CV Accuracy:    {metrics['cv_accuracy']:.4f}")
        print(f"  Final Accuracy: {metrics['final_accuracy']:.4f}")
        print(f"  Overfit Gap:    {metrics['overfit_gap']:.4f}  {gap_status}")
        print(f"  Avg Best Iter:  {metrics['avg_best_iteration']}")

        # Live prediction
        signal        = model.predict(df)
        signal.symbol = pair
        print(f"\n  Live Signal:")
        print(f"    Direction:    {signal.direction}")
        print(f"    Confidence:   {signal.confidence:.4f}")
        print(f"    RSI(14):      {signal.rsi:.2f}")
        print(f"    Stoch %K:     {signal.stochastic_k:.2f}")
        print(f"    CCI(20):      {signal.cci:.2f}")
        print(f"    Momentum:     {signal.momentum_strength:.3f}")

        # Top features
        imp = model.get_feature_importance().head(5)
        print(f"\n  Top 5 features:")
        for _, row in imp.iterrows():
            print(f"    {row['feature']:25s} {row['importance']:.0f}")

    # Summary
    print(f"\n{'='*60}")
    print("  SPRINT 5 SUMMARY — Momentum Model")
    print(f"{'='*60}")
    print(f"  {'Pair':<12} {'Trend CV':>10} {'Momentum CV':>12} {'Gap':>8} {'Iters':>6} {'Status':>10}")
    print(f"  {'-'*62}")
    for r in results:
        trend_cv = TREND_BASELINES.get(r["pair"], 0)
        status   = "✅ OK" if r["gap"] < 0.10 else "⚠️  Overfit"
        print(
            f"  {r['pair']:<12} "
            f"{trend_cv:>10.4f} "
            f"{r['cv']:>12.4f} "
            f"{r['gap']:>8.4f} "
            f"{r['avg_iter']:>6} "
            f"{status:>10}"
        )

    print("\n✅ Sprint 5 — Momentum Model training complete")
    print("   Next: Update live_signal.py and meta_model.py, then run tests")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())