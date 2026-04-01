"""
meta_stacker.py — Models Layer
LightGBM-based meta-learner (stacker) for the Meta-Model v2.

Replaces the v1 weighted average with a model that LEARNS optimal
specialist aggregation from historical data. The stacker:
  1. Runs all 6 specialist models on historical OHLCV data
  2. Collects their predictions as meta-features (direction + confidence)
  3. Adds cross-specialist features (agreement, spread, strength)
  4. Trains a LightGBM classifier on these meta-features
  5. At inference, converts Redis signals → meta-features → prediction

Meta-features (17 total):
  - Per specialist: direction_encoded (-1/0/+1), confidence — 6 × 2 = 12
  - Cross: agreement_count, avg_confidence, max_confidence,
           confidence_spread, directional_strength — 5

Location: src/models/meta_stacker.py

Usage:
    python -m src.models.meta_stacker           # train for all pairs
    python -m src.models.meta_stacker --test    # verify predictions
"""

import logging
import asyncio
import os
import sys
import pickle
from typing import Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.models.trend_model import TrendModel
from src.models.momentum_model import MomentumModel
from src.models.volatility_model import VolatilityModel
from src.models.volume_model import VolumeModel
from src.models.sentiment_model import SentimentModel
from src.models.onchain_model import OnChainModel
from src.data.database import Database

logger = logging.getLogger(__name__)

MODEL_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")
LABEL_UP        = "uptrend"
LABEL_DOWN      = "downtrend"
LABEL_SIDE      = "sideways"
FORWARD_CANDLES = 6
TREND_THRESHOLD = 0.008
N_CV_SPLITS     = 5
EARLY_STOP      = 20
N_TRIALS        = 60

DIRECTION_MAP = {LABEL_UP: 1.0, LABEL_SIDE: 0.0, LABEL_DOWN: -1.0}

SPECIALIST_ORDER = ["trend", "momentum", "volatility", "volume", "sentiment", "onchain"]
SPECIALIST_CLASSES = {
    "trend":      TrendModel,
    "momentum":   MomentumModel,
    "volatility": VolatilityModel,
    "volume":     VolumeModel,
    "sentiment":  SentimentModel,
    "onchain":    OnChainModel,
}

META_FEATURE_NAMES = []
for _s in SPECIALIST_ORDER:
    META_FEATURE_NAMES.append(f"{_s}_direction")
    META_FEATURE_NAMES.append(f"{_s}_confidence")
META_FEATURE_NAMES.extend([
    "agreement_count", "avg_confidence", "max_confidence",
    "confidence_spread", "directional_strength",
])


def create_labels(df: pd.DataFrame) -> pd.Series:
    """Same labeling as all specialist models."""
    future_return = (
        df["close"].shift(-FORWARD_CANDLES) - df["close"]
    ) / df["close"]
    labels = pd.Series(LABEL_SIDE, index=df.index)
    labels[future_return >  TREND_THRESHOLD] = LABEL_UP
    labels[future_return < -TREND_THRESHOLD] = LABEL_DOWN
    return labels


class MetaStacker:
    """
    LightGBM meta-learner that learns optimal specialist aggregation.
    Trained per trading pair.
    """

    def __init__(self) -> None:
        self.model:       Optional[lgb.Booster]  = None
        self.encoder:     Optional[LabelEncoder]  = None
        self.best_params: Optional[dict]          = None
        self.specialists: Dict[str, object]       = {}
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _load_specialists(self, pair: str) -> Dict[str, object]:
        """Load all 6 trained specialist models for a pair."""
        specialists = {}
        for name, cls in SPECIALIST_CLASSES.items():
            try:
                model = cls()
                model.load(pair)
                specialists[name] = model
            except FileNotFoundError:
                logger.warning(f"No {name} model for {pair} — skipping")
            except Exception as e:
                logger.error(f"Failed to load {name} for {pair}: {e}")
        return specialists

    def _generate_specialist_predictions(
        self, df: pd.DataFrame, pair: str
    ) -> Tuple[pd.DataFrame, pd.Index]:
        """
        Run all 6 specialists on historical data.
        Returns aligned meta-features DataFrame + common index.
        """
        self.specialists = self._load_specialists(pair)
        if len(self.specialists) < 6:
            logger.warning(f"Only {len(self.specialists)}/6 specialists loaded for {pair}")

        # Compute features + predictions for each specialist
        spec_results = {}
        for name, model in self.specialists.items():
            try:
                fe = model.feature_engineer
                df_feat = fe.compute_all(df.copy(), dropna=True)
                X = df_feat[model.feature_names].values
                probas = model.model.predict(X)  # (n_rows, 3)
                pred_idx = np.argmax(probas, axis=1)
                directions = model.encoder.inverse_transform(pred_idx)
                confidences = np.max(probas, axis=1)

                spec_results[name] = pd.DataFrame({
                    f"{name}_direction": [DIRECTION_MAP.get(d, 0.0) for d in directions],
                    f"{name}_confidence": confidences,
                }, index=df_feat.index)
            except Exception as e:
                logger.error(f"Failed to generate predictions for {name}: {e}")

        if not spec_results:
            raise RuntimeError("No specialist predictions generated")

        # Find common index across all specialists
        common_idx = spec_results[list(spec_results.keys())[0]].index
        for name, result_df in spec_results.items():
            common_idx = common_idx.intersection(result_df.index)

        logger.info(f"Common rows after alignment: {len(common_idx)}")

        # Build aligned meta-feature DataFrame
        meta_rows = []
        for idx in common_idx:
            row = {}
            directions = []
            confidences = []

            for name in SPECIALIST_ORDER:
                if name in spec_results:
                    d = spec_results[name].loc[idx, f"{name}_direction"]
                    c = spec_results[name].loc[idx, f"{name}_confidence"]
                else:
                    d, c = 0.0, 0.33
                row[f"{name}_direction"] = d
                row[f"{name}_confidence"] = c
                directions.append(d)
                confidences.append(c)

            # Cross-specialist features
            dir_counts = Counter(directions)
            majority_dir = dir_counts.most_common(1)[0][0]
            row["agreement_count"] = dir_counts[majority_dir]
            row["avg_confidence"] = float(np.mean(confidences))
            row["max_confidence"] = float(np.max(confidences))
            row["confidence_spread"] = float(np.max(confidences) - np.min(confidences))
            row["directional_strength"] = float(
                sum(d * c for d, c in zip(directions, confidences))
            )
            meta_rows.append(row)

        meta_df = pd.DataFrame(meta_rows, index=common_idx)
        return meta_df, common_idx

    def _build_meta_features_from_signals(self, signals: Dict[str, dict]) -> np.ndarray:
        """
        Convert Redis signal dicts → meta-feature vector.
        Used at inference time (live predictions).
        """
        row = {}
        directions = []
        confidences = []

        for name in SPECIALIST_ORDER:
            if name in signals:
                sig = signals[name]
                d_str = sig.get("direction", LABEL_SIDE)
                d = DIRECTION_MAP.get(d_str, 0.0)
                c = float(sig.get("confidence", 0.33))
            else:
                d, c = 0.0, 0.33
            row[f"{name}_direction"] = d
            row[f"{name}_confidence"] = c
            directions.append(d)
            confidences.append(c)

        dir_counts = Counter(directions)
        majority_dir = dir_counts.most_common(1)[0][0]
        row["agreement_count"] = dir_counts[majority_dir]
        row["avg_confidence"] = float(np.mean(confidences))
        row["max_confidence"] = float(np.max(confidences))
        row["confidence_spread"] = float(np.max(confidences) - np.min(confidences))
        row["directional_strength"] = float(
            sum(d * c for d, c in zip(directions, confidences))
        )

        return np.array([row[f] for f in META_FEATURE_NAMES]).reshape(1, -1)

    def tune(self, df: pd.DataFrame, pair: str) -> dict:
        """Tune stacker hyperparameters with Optuna."""
        logger.info(f"Tuning Meta-Stacker for {pair}...")

        meta_df, common_idx = self._generate_specialist_predictions(df, pair)
        labels = create_labels(df.loc[common_idx])

        # Trim forward candles and NaN labels
        meta_df = meta_df.iloc[:-FORWARD_CANDLES]
        labels  = labels.iloc[:-FORWARD_CANDLES]
        valid   = labels.notna()
        meta_df = meta_df[valid]
        labels  = labels[valid]

        X = meta_df[META_FEATURE_NAMES].values
        self.encoder = LabelEncoder()
        y = self.encoder.fit_transform(labels.values)

        logger.info(f"Tuning on {len(X)} samples, {X.shape[1]} meta-features")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "multiclass", "num_class": 3,
                "metric": "multi_logloss", "verbose": -1, "n_jobs": -1,
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 4, 31),
                "max_depth":         trial.suggest_int("max_depth", 2, 6),
                "min_data_in_leaf":  trial.suggest_int("min_data_in_leaf", 30, 150),
                "feature_fraction":  trial.suggest_float("feature_fraction", 0.3, 0.9),
                "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.4, 0.9),
                "bagging_freq":      trial.suggest_int("bagging_freq", 1, 10),
                "lambda_l1":         trial.suggest_float("lambda_l1", 0.01, 2.0, log=True),
                "lambda_l2":         trial.suggest_float("lambda_l2", 0.01, 2.0, log=True),
                "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.001, 0.1, log=True),
            }

            tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
            scores = []
            for train_idx, val_idx in tscv.split(X):
                td = lgb.Dataset(X[train_idx], label=y[train_idx])
                vd = lgb.Dataset(X[val_idx], label=y[val_idx], reference=td)
                b = lgb.train(
                    params, td, num_boost_round=300, valid_sets=[vd],
                    callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(-1)],
                )
                preds = np.argmax(b.predict(X[val_idx]), axis=1)
                scores.append(accuracy_score(y[val_idx], preds))
            return float(np.mean(scores))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

        self.best_params = study.best_params
        logger.info(f"Best stacker CV accuracy: {study.best_value:.4f}")
        return self.best_params

    def train(self, df: pd.DataFrame, pair: str, params: Optional[dict] = None) -> dict:
        """Train the stacker on meta-features."""
        logger.info(f"Training Meta-Stacker for {pair}...")

        meta_df, common_idx = self._generate_specialist_predictions(df, pair)
        labels = create_labels(df.loc[common_idx])

        meta_df = meta_df.iloc[:-FORWARD_CANDLES]
        labels  = labels.iloc[:-FORWARD_CANDLES]
        valid   = labels.notna()
        meta_df = meta_df[valid]
        labels  = labels[valid]

        X = meta_df[META_FEATURE_NAMES].values
        self.encoder = LabelEncoder()
        y = self.encoder.fit_transform(labels.values)

        logger.info(f"Training on {len(X)} samples, {X.shape[1]} meta-features")
        logger.info(f"Classes: {list(self.encoder.classes_)}")
        logger.info(f"Label distribution: {dict(zip(*np.unique(labels.values, return_counts=True)))}")

        if params:
            lgb_params = params
        elif self.best_params:
            lgb_params = self.best_params
        else:
            lgb_params = {
                "learning_rate": 0.03, "num_leaves": 8, "max_depth": 3,
                "min_data_in_leaf": 60, "feature_fraction": 0.7,
                "bagging_fraction": 0.7, "bagging_freq": 5,
                "lambda_l1": 0.3, "lambda_l2": 0.3, "min_gain_to_split": 0.03,
            }

        full_params = {
            "objective": "multiclass", "num_class": 3,
            "metric": "multi_logloss", "verbose": -1, "n_jobs": -1,
            **lgb_params,
        }

        tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
        fold_scores = []
        best_iters  = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            td = lgb.Dataset(X[train_idx], label=y[train_idx])
            vd = lgb.Dataset(X[val_idx], label=y[val_idx], reference=td)
            b = lgb.train(
                full_params, td, num_boost_round=300, valid_sets=[vd],
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(-1)],
            )
            preds = np.argmax(b.predict(X[val_idx]), axis=1)
            acc = accuracy_score(y[val_idx], preds)
            fold_scores.append(acc)
            best_iters.append(b.best_iteration)
            logger.info(f"Fold {fold+1}/{N_CV_SPLITS}: {acc:.4f} (iter={b.best_iteration})")

        mean_cv = float(np.mean(fold_scores))
        avg_iter = int(np.mean(best_iters))

        # Final model
        full_data = lgb.Dataset(X, label=y)
        self.model = lgb.train(
            full_params, full_data, num_boost_round=avg_iter,
            callbacks=[lgb.log_evaluation(-1)],
        )

        y_pred = np.argmax(self.model.predict(X), axis=1)
        final_acc = float(accuracy_score(y, y_pred))
        gap = final_acc - mean_cv

        report = classification_report(
            y, y_pred, target_names=self.encoder.classes_,
            output_dict=True, zero_division=0,
        )

        status = "✅" if gap < 0.10 else "⚠️"
        logger.info(f"Stacker CV: {mean_cv:.4f}, Final: {final_acc:.4f}, Gap: {gap:.4f} {status}")

        return {
            "cv_accuracy": mean_cv, "final_accuracy": final_acc,
            "overfit_gap": gap, "fold_scores": fold_scores,
            "best_iterations": best_iters, "avg_best_iteration": avg_iter,
            "report": report,
        }

    def predict_from_signals(self, signals: Dict[str, dict]) -> Tuple[str, float]:
        """
        Predict direction + confidence from Redis signal dicts.
        Returns (direction_str, confidence_float).
        """
        if self.model is None:
            raise RuntimeError("Stacker not trained. Call train() or load() first.")

        X = self._build_meta_features_from_signals(signals)
        probas = self.model.predict(X)[0]

        pred_idx   = np.argmax(probas)
        direction  = self.encoder.classes_[pred_idx]
        confidence = float(np.max(probas))

        return direction, confidence

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Stacker not trained.")
        importance = self.model.feature_importance(importance_type="gain")
        return pd.DataFrame({
            "feature": META_FEATURE_NAMES, "importance": importance,
        }).sort_values("importance", ascending=False)

    def save(self, pair: str) -> str:
        path = os.path.join(MODEL_DIR, f"meta_stacker_{pair.replace('/', '')}.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model, "encoder": self.encoder,
                "params": self.best_params,
            }, f)
        logger.info(f"Meta-Stacker saved to {path}")
        return path

    def load(self, pair: str) -> None:
        path = os.path.join(MODEL_DIR, f"meta_stacker_{pair.replace('/', '')}.pkl")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model       = data["model"]
        self.encoder     = data["encoder"]
        self.best_params = data.get("params")
        logger.info(f"Meta-Stacker loaded from {path}")


# ── Training Script ───────────────────────────────────────────

async def main() -> None:
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")

    do_tune = "--no-tune" not in sys.argv
    test_mode = "--test" in sys.argv

    db = Database()
    await db.connect()

    pairs   = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
    results = []

    if test_mode:
        print(f"\n{'='*60}")
        print("  META-STACKER TEST — Verify Predictions")
        print(f"{'='*60}")

        for pair in pairs:
            stacker = MetaStacker()
            try:
                stacker.load(pair)
            except FileNotFoundError:
                print(f"\n  {pair}: No stacker found — train first")
                continue

            # Test with mock signals
            signals = {
                "trend":      {"direction": "sideways", "confidence": 0.55},
                "momentum":   {"direction": "sideways", "confidence": 0.60},
                "volatility": {"direction": "sideways", "confidence": 0.70},
                "volume":     {"direction": "sideways", "confidence": 0.55},
                "sentiment":  {"direction": "sideways", "confidence": 0.58},
                "onchain":    {"direction": "sideways", "confidence": 0.65},
            }
            direction, confidence = stacker.predict_from_signals(signals)
            print(f"\n  {pair}: {direction} conf={confidence:.4f} (all sideways input)")

            # Test with mixed signals
            signals_mixed = {
                "trend":      {"direction": "uptrend",   "confidence": 0.75},
                "momentum":   {"direction": "uptrend",   "confidence": 0.72},
                "volatility": {"direction": "uptrend",   "confidence": 0.68},
                "volume":     {"direction": "uptrend",   "confidence": 0.70},
                "sentiment":  {"direction": "sideways",  "confidence": 0.55},
                "onchain":    {"direction": "downtrend", "confidence": 0.45},
            }
            d2, c2 = stacker.predict_from_signals(signals_mixed)
            print(f"  {pair}: {d2} conf={c2:.4f} (4 up, 1 side, 1 down)")

            imp = stacker.get_feature_importance().head(5)
            print(f"  Top features:")
            for _, r in imp.iterrows():
                print(f"    {r['feature']:25s} {r['importance']:.0f}")

        print("\n✅ Meta-Stacker test complete")
        await db.disconnect()
        return

    for pair in pairs:
        print(f"\n{'='*60}")
        print(f"  {'Tuning + Training' if do_tune else 'Training'} Meta-Stacker: {pair}")
        print(f"{'='*60}")

        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        stacker = MetaStacker()

        if do_tune:
            best_params = stacker.tune(df, pair)
            print(f"\n  Best params:")
            for k, v in best_params.items():
                print(f"    {k:25s} {v:.4f}" if isinstance(v, float) else f"    {k:25s} {v}")

        metrics = stacker.train(df, pair)
        stacker.save(pair)

        results.append({
            "pair": pair, "cv": metrics["cv_accuracy"],
            "final": metrics["final_accuracy"], "gap": metrics["overfit_gap"],
            "avg_iter": metrics["avg_best_iteration"],
        })

        gap_status = "✅ OK" if metrics["overfit_gap"] < 0.10 else "⚠️  High"
        print(f"\n  Stacker CV:     {metrics['cv_accuracy']:.4f}")
        print(f"  Final Accuracy: {metrics['final_accuracy']:.4f}")
        print(f"  Overfit Gap:    {metrics['overfit_gap']:.4f}  {gap_status}")
        print(f"  Avg Best Iter:  {metrics['avg_best_iteration']}")

        imp = stacker.get_feature_importance().head(5)
        print(f"\n  Top 5 meta-features:")
        for _, r in imp.iterrows():
            print(f"    {r['feature']:25s} {r['importance']:.0f}")

    print(f"\n{'='*60}")
    print("  META-STACKER SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Pair':<12} {'Stacker CV':>10} {'Gap':>8} {'Iter':>5} {'Status':>8}")
    print(f"  {'-'*46}")
    for r in results:
        status = "✅" if r["gap"] < 0.10 else "⚠️"
        print(f"  {r['pair']:<12} {r['cv']:>10.4f} {r['gap']:>8.4f} {r['avg_iter']:>5} {status:>8}")

    print("\n✅ Meta-Stacker training complete — v2 ready")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())