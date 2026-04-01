"""
trend_model.py — Models Layer
Specialist Model #1: Trend Model.
Classifies market trend direction as Uptrend, Downtrend, or Sideways.
Uses LightGBM trained on technical indicator features from OHLCV data.
Outputs: direction label + confidence score + invalidation level.
Location: src/models/trend_model.py

Day 10 fix v2: Root cause was final model training all 200 rounds
with no early stopping, while CV folds stopped at ~30-50 rounds.
Key changes from v1:
  - Track best_iteration from each CV fold
  - Final model uses average best_iteration (not 200 rounds)
  - Even more aggressive regularisation
  - max_depth: 4 -> 3
  - min_data_in_leaf: 50 -> 80
  - lambda_l1/l2: 0.1 -> 0.5
  - feature_fraction: 0.7 -> 0.5
"""

import logging
import asyncio
import os
import sys
import pickle
from typing import Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.features import FeatureEngineer
from src.data.database import Database

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────
MODEL_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")
LABEL_UP        = "uptrend"
LABEL_DOWN      = "downtrend"
LABEL_SIDE      = "sideways"
FORWARD_CANDLES = 6      # 6h ahead on 1h timeframe
TREND_THRESHOLD = 0.008  # 0.8% move required to label as trend


@dataclass
class TrendSignal:
    """
    Structured output from the Trend Model.
    Passed to the Meta-Model for aggregation.
    """
    symbol:             str
    direction:          str    # 'uptrend', 'downtrend', 'sideways'
    confidence:         float  # 0.0 to 1.0
    strength:           float  # ADX value
    invalidation_price: float  # Price that proves this signal wrong
    ema_21:             float
    ema_50:             float
    adx:                float


def create_labels(df: pd.DataFrame) -> pd.Series:
    """
    Creates trend labels by looking FORWARD_CANDLES ahead.
    Teaches the model to predict future trend, not describe the past.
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


class TrendModel:
    """
    LightGBM classifier predicting trend direction for next N hours.
    Regularised to prevent overfitting on small crypto datasets.
    """

    def __init__(self) -> None:
        self.model:   Optional[lgb.Booster]  = None
        self.encoder: Optional[LabelEncoder] = None
        self.feature_engineer = FeatureEngineer()
        self.feature_names    = self.feature_engineer.get_feature_names()
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _get_params(self) -> dict:
        """
        LightGBM hyperparameters — v2, even more constrained.
        The #1 cause of overfitting was: CV folds early-stopped at
        ~30-50 rounds, but final model ran all 200 rounds unchecked.
        Now we also tighten tree complexity further.
        """
        return {
            "objective":         "multiclass",
            "num_class":         3,
            "metric":            "multi_logloss",
            "learning_rate":     0.03,
            "num_leaves":        10,       # v1=15, v0=31 — very shallow
            "max_depth":         3,        # v1=4,  v0=6  — hard cap
            "min_data_in_leaf":  80,       # v1=50, v0=20 — needs real evidence
            "feature_fraction":  0.5,      # v1=0.7 — only half the features per tree
            "bagging_fraction":  0.6,      # v1=0.7 — more randomness
            "bagging_freq":      5,
            "lambda_l1":         0.5,      # v1=0.1 — stronger L1
            "lambda_l2":         0.5,      # v1=0.1 — stronger L2
            "min_gain_to_split": 0.05,     # v1=0.01 — harder to justify a split
            "verbose":           -1,
            "n_jobs":            -1,
        }

    def train(self, df: pd.DataFrame) -> dict:
        """
        Trains with TimeSeriesSplit cross-validation.
        v2 fix: tracks best_iteration per fold, then uses the AVERAGE
        best iteration for the final model — so it trains exactly as
        long as CV says is optimal, not a fixed 200 rounds.
        """
        logger.info("Starting Trend Model training (v2)...")

        # Feature engineering
        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        labels  = create_labels(df_feat)

        # Remove rows without future labels
        df_feat = df_feat.iloc[:-FORWARD_CANDLES]
        labels  = labels.iloc[:-FORWARD_CANDLES]

        valid   = labels.notna()
        df_feat = df_feat[valid]
        labels  = labels[valid]

        X = df_feat[self.feature_names].values
        y = labels.values

        # Encode labels
        self.encoder  = LabelEncoder()
        y_encoded     = self.encoder.fit_transform(y)

        logger.info(f"Training on {len(X)} samples, {X.shape[1]} features")
        logger.info(f"Classes: {list(self.encoder.classes_)}")

        # TimeSeriesSplit — 5 folds, respects time order
        tscv            = TimeSeriesSplit(n_splits=5)
        fold_scores     = []
        best_iterations = []
        params          = self._get_params()

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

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
                        stopping_rounds=20, verbose=False
                    ),
                    lgb.log_evaluation(period=-1),
                ]
            )

            val_pred_proba = booster.predict(X_val)
            val_pred       = np.argmax(val_pred_proba, axis=1)
            acc            = accuracy_score(y_val, val_pred)
            fold_scores.append(acc)
            best_iterations.append(booster.best_iteration)
            logger.info(
                f"Fold {fold+1}/5 accuracy: {acc:.4f} "
                f"(best_iteration={booster.best_iteration})"
            )

        mean_acc    = np.mean(fold_scores)
        avg_best_it = int(np.mean(best_iterations))
        logger.info(f"Mean CV accuracy: {mean_acc:.4f}")
        logger.info(
            f"Best iterations per fold: {best_iterations} "
            f"→ using avg={avg_best_it} for final model"
        )

        # ── KEY FIX: Final model uses avg best iteration, NOT 200 ──
        full_data  = lgb.Dataset(X, label=y_encoded)
        self.model = lgb.train(
            params,
            full_data,
            num_boost_round=avg_best_it,
            callbacks=[lgb.log_evaluation(period=-1)],
        )

        # Final evaluation on training set
        y_pred_proba = self.model.predict(X)
        y_pred       = np.argmax(y_pred_proba, axis=1)
        final_acc    = accuracy_score(y_encoded, y_pred)

        report = classification_report(
            y_encoded, y_pred,
            target_names=self.encoder.classes_,
            output_dict=True
        )

        # Check overfit gap
        overfit_gap = final_acc - mean_acc
        if overfit_gap > 0.10:
            logger.warning(
                f"Overfit gap is {overfit_gap:.3f} "
                f"(final={final_acc:.3f}, cv={mean_acc:.3f}). "
                f"Consider more regularisation."
            )
        else:
            logger.info(
                f"✅ Overfit gap acceptable: {overfit_gap:.3f} "
                f"(final={final_acc:.3f}, cv={mean_acc:.3f})"
            )

        return {
            "cv_accuracy":        mean_acc,
            "final_accuracy":     final_acc,
            "overfit_gap":        overfit_gap,
            "fold_scores":        fold_scores,
            "best_iterations":    best_iterations,
            "avg_best_iteration": avg_best_it,
            "report":             report,
        }

    def predict(self, df: pd.DataFrame) -> TrendSignal:
        """
        Generates a trend signal from the most recent candle.
        Called in real-time by the Meta-Model.
        """
        if self.model is None:
            raise RuntimeError(
                "Model not trained. Call train() or load() first."
            )

        df_feat = self.feature_engineer.compute_all(df, dropna=True)

        if len(df_feat) == 0:
            raise ValueError("Not enough data after feature computation")

        latest = df_feat.iloc[-1]
        X      = latest[self.feature_names].values.reshape(1, -1)
        proba  = self.model.predict(X)[0]

        pred_class = self.encoder.classes_[np.argmax(proba)]
        confidence = float(np.max(proba))

        price = float(latest["close"])
        atr   = float(latest["atr_14"])

        if pred_class == LABEL_UP:
            invalidation = price - (2 * atr)
        elif pred_class == LABEL_DOWN:
            invalidation = price + (2 * atr)
        else:
            invalidation = price - atr

        return TrendSignal(
            symbol=             "UNKNOWN",
            direction=          pred_class,
            confidence=         confidence,
            strength=           float(latest["adx"]),
            invalidation_price= invalidation,
            ema_21=             float(latest["ema_21"]),
            ema_50=             float(latest["ema_50"]),
            adx=                float(latest["adx"]),
        )

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Returns feature importance scores.
        Shows which indicators drive the model's predictions.
        """
        if self.model is None:
            raise RuntimeError("Model not trained.")

        importance = self.model.feature_importance(importance_type="gain")
        df_imp = pd.DataFrame({
            "feature":    self.feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
        return df_imp

    def save(self, symbol: str) -> str:
        """Saves trained model and encoder to disk."""
        path = os.path.join(
            MODEL_DIR,
            f"trend_model_{symbol.replace('/','')}.pkl"
        )
        with open(path, "wb") as f:
            pickle.dump(
                {"model": self.model, "encoder": self.encoder}, f
            )
        logger.info(f"Model saved to {path}")
        return path

    def load(self, symbol: str) -> None:
        """Loads a saved model from disk."""
        path = os.path.join(
            MODEL_DIR,
            f"trend_model_{symbol.replace('/','')}.pkl"
        )
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model   = data["model"]
        self.encoder = data["encoder"]
        logger.info(f"Model loaded from {path}")


async def main() -> None:
    """
    Day 10 v2 — Retrain with best-iteration fix.
    Goal: overfit gap < 0.10
    """
    logging.basicConfig(
        level="INFO",
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    db = Database()
    await db.connect()

    pairs   = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
    results = []

    for pair in pairs:
        print(f"\n{'='*60}")
        print(f"  Training {pair}")
        print(f"{'='*60}")

        df      = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model   = TrendModel()
        metrics = model.train(df)
        model.save(pair)

        results.append({
            "pair":     pair,
            "cv":       metrics["cv_accuracy"],
            "final":    metrics["final_accuracy"],
            "gap":      metrics["overfit_gap"],
            "avg_iter": metrics["avg_best_iteration"],
        })

        print(f"  CV Accuracy:      {metrics['cv_accuracy']:.4f}")
        print(f"  Final Accuracy:   {metrics['final_accuracy']:.4f}")
        print(f"  Overfit Gap:      {metrics['overfit_gap']:.4f}  "
              f"{'✅ OK' if metrics['overfit_gap'] < 0.10 else '⚠️  Still high'}")
        print(f"  Avg Best Iter:    {metrics['avg_best_iteration']}  "
              f"(per fold: {metrics['best_iterations']})")

        # Show live prediction
        signal        = model.predict(df)
        signal.symbol = pair
        print(f"\n  Live Signal:")
        print(f"    Direction:    {signal.direction}")
        print(f"    Confidence:   {signal.confidence:.4f}")
        print(f"    ADX:          {signal.adx:.2f}")
        print(f"    Invalidation: {signal.invalidation_price:.2f}")

        # Show top 5 most important features
        imp = model.get_feature_importance().head(5)
        print(f"\n  Top 5 features:")
        for _, row in imp.iterrows():
            print(f"    {row['feature']:25s} {row['importance']:.0f}")

    # Summary
    print(f"\n{'='*60}")
    print("  SUMMARY (v2 — best iteration fix)")
    print(f"{'='*60}")
    print(f"  {'Pair':<12} {'CV':>8} {'Final':>8} {'Gap':>8} {'Iters':>6} {'Status':>10}")
    print(f"  {'-'*58}")
    for r in results:
        status = "✅ OK" if r["gap"] < 0.10 else "⚠️  Overfit"
        print(f"  {r['pair']:<12} "
              f"{r['cv']:>8.4f} "
              f"{r['final']:>8.4f} "
              f"{r['gap']:>8.4f} "
              f"{r['avg_iter']:>6} "
              f"{status:>10}")

    print("\n✅ Day 10 v2 complete")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())