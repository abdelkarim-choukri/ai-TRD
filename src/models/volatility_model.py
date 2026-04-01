"""
volatility_model.py — Models Layer
Specialist Model #3: Volatility Model.
Classifies volatility regime to help the Meta-Model gauge forecast reliability.
Uses LightGBM trained on 28 volatility-specific features.

Location: src/models/volatility_model.py

Usage:
    python -m src.models.volatility_model           # train + tune
    python -m src.models.volatility_model --no-tune  # train only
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

from src.models.volatility_features import VolatilityFeatureEngineer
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


@dataclass
class VolatilitySignal:
    """Structured output from the Volatility Model."""
    symbol:             str
    direction:          str
    confidence:         float
    hv_20:              float
    atr_14:             float
    bb_width:           float
    vol_regime:         str       # 'high', 'low', 'normal'
    vol_zscore:         float
    invalidation_price: float


def create_labels(df: pd.DataFrame) -> pd.Series:
    future_return = (df["close"].shift(-FORWARD_CANDLES) - df["close"]) / df["close"]
    labels = pd.Series(LABEL_SIDE, index=df.index)
    labels[future_return >  TREND_THRESHOLD] = LABEL_UP
    labels[future_return < -TREND_THRESHOLD] = LABEL_DOWN
    counts = labels.value_counts()
    logger.info(f"Label distribution: {counts.to_dict()}")
    return labels


class VolatilityModel:
    """LightGBM classifier predicting direction from volatility features."""

    def __init__(self) -> None:
        self.model:   Optional[lgb.Booster]  = None
        self.encoder: Optional[LabelEncoder] = None
        self.feature_engineer = VolatilityFeatureEngineer()
        self.feature_names    = self.feature_engineer.get_feature_names()
        self.best_params:     Optional[dict]  = None
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _prepare_data(self, df: pd.DataFrame) -> tuple:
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
        logger.info("Starting Volatility Model tuning...")
        X, y, _ = self._prepare_data(df)
        logger.info(f"Tuning on {len(X)} samples, {X.shape[1]} features")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "multiclass", "num_class": 3,
                "metric": "multi_logloss", "verbose": -1, "n_jobs": -1,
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
            tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
            scores = []
            for train_idx, val_idx in tscv.split(X):
                td = lgb.Dataset(X[train_idx], label=y[train_idx])
                vd = lgb.Dataset(X[val_idx], label=y[val_idx], reference=td)
                b = lgb.train(params, td, num_boost_round=300, valid_sets=[vd],
                    callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(-1)])
                scores.append(accuracy_score(y[val_idx], np.argmax(b.predict(X[val_idx]), axis=1)))
            return float(np.mean(scores))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
        self.best_params = study.best_params
        logger.info(f"Best CV accuracy: {study.best_value:.4f}")
        return self.best_params

    def train(self, df: pd.DataFrame, params: Optional[dict] = None) -> dict:
        logger.info("Starting Volatility Model training...")
        X, y, _ = self._prepare_data(df)
        logger.info(f"Training on {len(X)} samples, {X.shape[1]} features")
        logger.info(f"Classes: {list(self.encoder.classes_)}")

        if params:
            lgb_params = params
        elif self.best_params:
            lgb_params = self.best_params
        else:
            lgb_params = {"learning_rate": 0.03, "num_leaves": 10, "max_depth": 3,
                "min_data_in_leaf": 80, "feature_fraction": 0.5, "bagging_fraction": 0.6,
                "bagging_freq": 5, "lambda_l1": 0.5, "lambda_l2": 0.5, "min_gain_to_split": 0.05}

        full_params = {"objective": "multiclass", "num_class": 3,
            "metric": "multi_logloss", "verbose": -1, "n_jobs": -1, **lgb_params}

        tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
        fold_scores, best_iterations = [], []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            td = lgb.Dataset(X[train_idx], label=y[train_idx])
            vd = lgb.Dataset(X[val_idx], label=y[val_idx], reference=td)
            b = lgb.train(full_params, td, num_boost_round=300, valid_sets=[vd],
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(-1)])
            acc = accuracy_score(y[val_idx], np.argmax(b.predict(X[val_idx]), axis=1))
            fold_scores.append(acc)
            best_iterations.append(b.best_iteration)
            logger.info(f"Fold {fold+1}/{N_CV_SPLITS} accuracy: {acc:.4f} (iter={b.best_iteration})")

        mean_cv = float(np.mean(fold_scores))
        avg_best_it = int(np.mean(best_iterations))
        logger.info(f"Mean CV: {mean_cv:.4f}, iters: {best_iterations} -> avg={avg_best_it}")

        full_data = lgb.Dataset(X, label=y)
        self.model = lgb.train(full_params, full_data, num_boost_round=avg_best_it,
            callbacks=[lgb.log_evaluation(-1)])

        y_pred = np.argmax(self.model.predict(X), axis=1)
        final_acc = float(accuracy_score(y, y_pred))
        gap = final_acc - mean_cv

        report = classification_report(y, y_pred, target_names=self.encoder.classes_,
            output_dict=True, zero_division=0)

        if gap > 0.10:
            logger.warning(f"Overfit gap: {gap:.3f} (final={final_acc:.3f}, cv={mean_cv:.3f})")
        else:
            logger.info(f"Overfit gap: {gap:.3f} (final={final_acc:.3f}, cv={mean_cv:.3f})")

        return {"cv_accuracy": mean_cv, "final_accuracy": final_acc, "overfit_gap": gap,
            "fold_scores": fold_scores, "best_iterations": best_iterations,
            "avg_best_iteration": avg_best_it, "report": report}

    def predict(self, df: pd.DataFrame) -> VolatilitySignal:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        if len(df_feat) == 0:
            raise ValueError("Not enough data after feature computation")

        latest = df_feat.iloc[-1]
        X = latest[self.feature_names].values.reshape(1, -1)
        proba = self.model.predict(X)[0]
        pred_class = self.encoder.classes_[np.argmax(proba)]
        confidence = float(np.max(proba))
        price = float(latest["close"])
        atr = float(latest["atr_14"])

        if pred_class == LABEL_UP:
            invalidation = price - (2 * atr)
        elif pred_class == LABEL_DOWN:
            invalidation = price + (2 * atr)
        else:
            invalidation = price - (1.5 * atr)

        vz = float(latest["vol_zscore"])
        vol_regime = "high" if vz > 1.0 else ("low" if vz < -1.0 else "normal")

        return VolatilitySignal(
            symbol="UNKNOWN", direction=pred_class, confidence=confidence,
            hv_20=float(latest["hv_20"]), atr_14=atr,
            bb_width=float(latest["bb_width"]), vol_regime=vol_regime,
            vol_zscore=vz, invalidation_price=round(invalidation, 2))

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        importance = self.model.feature_importance(importance_type="gain")
        return pd.DataFrame({"feature": self.feature_names, "importance": importance}
        ).sort_values("importance", ascending=False)

    def save(self, symbol: str) -> str:
        path = os.path.join(MODEL_DIR, f"volatility_model_{symbol.replace('/', '')}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "encoder": self.encoder, "params": self.best_params}, f)
        logger.info(f"Volatility model saved to {path}")
        return path

    def load(self, symbol: str) -> None:
        path = os.path.join(MODEL_DIR, f"volatility_model_{symbol.replace('/', '')}.pkl")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.encoder = data["encoder"]
        self.best_params = data.get("params")
        logger.info(f"Volatility model loaded from {path}")


PREV_BASELINES = {
    "BTC/USDT": {"trend": 0.5358, "momentum": 0.5484},
    "ETH/USDT": {"trend": 0.4789, "momentum": 0.4559},
    "SOL/USDT": {"trend": 0.4167, "momentum": 0.4025},
    "BNB/USDT": {"trend": 0.5485, "momentum": 0.5596},
}


async def main() -> None:
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
    do_tune = "--no-tune" not in sys.argv

    db = Database()
    await db.connect()

    pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
    results = []

    for pair in pairs:
        print(f"\n{'='*60}")
        print(f"  {'Tuning + Training' if do_tune else 'Training'} Volatility Model: {pair}")
        print(f"{'='*60}")

        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = VolatilityModel()

        if do_tune:
            best_params = model.tune(df)
            print(f"\n  Best params:")
            for k, v in best_params.items():
                print(f"    {k:25s} {v:.4f}" if isinstance(v, float) else f"    {k:25s} {v}")

        metrics = model.train(df)
        model.save(pair)

        if model.best_params:
            pp = os.path.join(MODEL_DIR, f"volatility_params_{pair.replace('/', '')}.json")
            with open(pp, "w") as f:
                json.dump({"best_params": model.best_params, "cv_accuracy": metrics["cv_accuracy"]}, f, indent=2)

        results.append({"pair": pair, "cv": metrics["cv_accuracy"],
            "final": metrics["final_accuracy"], "gap": metrics["overfit_gap"],
            "avg_iter": metrics["avg_best_iteration"]})

        gap_s = "OK" if metrics["overfit_gap"] < 0.10 else "High"
        print(f"\n  CV Accuracy:    {metrics['cv_accuracy']:.4f}")
        print(f"  Final Accuracy: {metrics['final_accuracy']:.4f}")
        print(f"  Overfit Gap:    {metrics['overfit_gap']:.4f}  {gap_s}")
        print(f"  Avg Best Iter:  {metrics['avg_best_iteration']}")

        signal = model.predict(df)
        signal.symbol = pair
        print(f"\n  Live Signal:")
        print(f"    Direction:    {signal.direction}")
        print(f"    Confidence:   {signal.confidence:.4f}")
        print(f"    HV(20):       {signal.hv_20:.4f}")
        print(f"    ATR(14):      {signal.atr_14:.2f}")
        print(f"    BB Width:     {signal.bb_width:.4f}")
        print(f"    Vol Regime:   {signal.vol_regime}")
        print(f"    Vol Z-Score:  {signal.vol_zscore:.2f}")

        imp = model.get_feature_importance().head(5)
        print(f"\n  Top 5 features:")
        for _, row in imp.iterrows():
            print(f"    {row['feature']:25s} {row['importance']:.0f}")

    print(f"\n{'='*60}")
    print("  SPRINT 6 SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Pair':<12} {'Trend':>8} {'Mom':>8} {'Vol':>8} {'Gap':>8} {'Iters':>6} {'Status':>8}")
    print(f"  {'-'*60}")
    for r in results:
        bl = PREV_BASELINES.get(r["pair"], {})
        s = "OK" if r["gap"] < 0.10 else "High"
        print(f"  {r['pair']:<12} {bl.get('trend',0):>8.4f} {bl.get('momentum',0):>8.4f} "
              f"{r['cv']:>8.4f} {r['gap']:>8.4f} {r['avg_iter']:>6} {s:>8}")

    print("\n  Sprint 6 — Volatility Model training complete")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())

    