"""
retrain_sprint11.py — Models Layer
Sprint 11: Retrains all 6 specialist models × 4 pairs with the new
multi-timeframe features added to each specialist's feature matrix.

What changes vs Sprint 9:
  - Each specialist now gets +20 MTF features on top of its existing ones
  - Models are retrained from scratch with Optuna tuning (60 trials/pair)
  - Old .pkl files are backed up before overwriting

Run:
    python -m src.models.retrain_sprint11

Expected time: ~20-30 minutes (60 Optuna trials × 24 models)
Location: src/models/retrain_sprint11.py
"""

import asyncio
import json
import logging
import os
import pickle
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
BACKUP_DIR   = PROJECT_ROOT / "models" / "sprint10_backup"

TRADING_PAIRS = os.getenv(
    "TRADING_PAIRS", "BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT"
).split(",")

OPTUNA_TRIALS = 60
LABEL_THRESHOLD = 0.005  # 0.5% move = uptrend/downtrend label
LOOKAHEAD_HOURS = 12

LABEL_MAP = {"downtrend": 0, "sideways": 1, "uptrend": 2}

# Specialist config — matches existing model file naming
SPECIALISTS = {
    "trend":      {"model_prefix": "trend_model",      "params_prefix": "trend_params"},
    "momentum":   {"model_prefix": "momentum_model",   "params_prefix": "momentum_params"},
    "volatility": {"model_prefix": "volatility_model", "params_prefix": "volatility_params"},
    "volume":     {"model_prefix": "volume_model",     "params_prefix": "volume_params"},
    "sentiment":  {"model_prefix": "sentiment_model",  "params_prefix": "sentiment_params"},
    "onchain":    {"model_prefix": "onchain_model",    "params_prefix": "onchain_params"},
}


def backup_existing_models() -> None:
    """Back up current models before overwriting."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    for f in MODELS_DIR.glob("*.pkl"):
        shutil.copy2(f, BACKUP_DIR / f.name)
        count += 1
    for f in MODELS_DIR.glob("*.json"):
        shutil.copy2(f, BACKUP_DIR / f.name)
        count += 1
    logger.info(f"Backed up {count} model files to {BACKUP_DIR}")


def create_labels(df: pd.DataFrame) -> pd.Series:
    """3-class labels: downtrend=0, sideways=1, uptrend=2."""
    future_return = df["close"].pct_change(periods=LOOKAHEAD_HOURS).shift(-LOOKAHEAD_HOURS)
    labels = pd.Series("sideways", index=df.index)
    labels[future_return > LABEL_THRESHOLD]  = "uptrend"
    labels[future_return < -LABEL_THRESHOLD] = "downtrend"
    return labels.map(LABEL_MAP)


def get_specialist_features(specialist: str, df: pd.DataFrame) -> pd.DataFrame:
    """Build specialist features using the existing feature engineer classes."""
    if specialist == "trend":
        from src.models.features import FeatureEngineer
        return FeatureEngineer().compute_all(df, dropna=True)
    elif specialist == "momentum":
        from src.models.momentum_features import MomentumFeatureEngineer
        return MomentumFeatureEngineer().compute_all(df, dropna=True)
    elif specialist == "volatility":
        from src.models.volatility_features import VolatilityFeatureEngineer
        return VolatilityFeatureEngineer().compute_all(df, dropna=True)
    elif specialist == "volume":
        from src.models.volume_features import VolumeFeatureEngineer
        return VolumeFeatureEngineer().compute_all(df, dropna=True)
    elif specialist == "sentiment":
        from src.models.sentiment_features import SentimentFeatureEngineer
        return SentimentFeatureEngineer().compute_all(df, dropna=True)
    elif specialist == "onchain":
        from src.models.onchain_features import OnChainFeatureEngineer
        return OnChainFeatureEngineer().compute_all(df, dropna=True)
    else:
        raise ValueError(f"Unknown specialist: {specialist}")


def build_full_features(
    specialist: str,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame = None,
) -> pd.DataFrame:
    """Specialist features + MTF features."""
    from src.models.multi_timeframe_features import compute_multi_timeframe_features

    spec_feats = get_specialist_features(specialist, df_1h)
    mtf_feats  = compute_multi_timeframe_features(df_1h, df_4h, df_1d)

    # Align lengths
    n = min(len(spec_feats), len(mtf_feats))
    spec_feats = spec_feats.iloc[-n:].reset_index(drop=True)
    mtf_feats  = mtf_feats.iloc[-n:].reset_index(drop=True)

    combined = pd.concat([spec_feats, mtf_feats], axis=1)
    logger.info(
        f"    {specialist}: {len(spec_feats.columns)} specialist "
        f"+ {len(mtf_feats.columns)} MTF "
        f"= {len(combined.columns)} total features"
    )
    return combined


def tune_and_train(
    X: np.ndarray,
    y: np.ndarray,
    specialist: str,
    pair: str,
) -> tuple[lgb.Booster, dict, dict]:
    """Optuna tuning + final LightGBM training."""

    def objective(trial):
        params = {
            "objective":       "multiclass",
            "num_class":       3,
            "metric":          "multi_logloss",
            "verbosity":       -1,
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15),
            "num_leaves":      trial.suggest_int("num_leaves", 4, 31),
            "max_depth":       trial.suggest_int("max_depth", 2, 7),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq":    trial.suggest_int("bagging_freq", 1, 7),
            "lambda_l1":       trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            "lambda_l2":       trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        ds = lgb.Dataset(X, label=y)
        cv = lgb.cv(
            params, ds,
            num_boost_round=200,
            nfold=5,
            stratified=True,
            seed=42,
            callbacks=[lgb.early_stopping(20, verbose=False),
                       lgb.log_evaluation(-1)],
        )
        return min(cv["valid multi_logloss-mean"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)

    best_params = {
        **study.best_params,
        "objective": "multiclass",
        "num_class": 3,
        "metric":    "multi_logloss",
        "verbosity": -1,
    }

    # Final CV with best params to get best_iteration
    ds = lgb.Dataset(X, label=y)
    cv = lgb.cv(
        best_params, ds,
        num_boost_round=200,
        nfold=5,
        stratified=True,
        seed=42,
        callbacks=[lgb.early_stopping(20, verbose=False),
                   lgb.log_evaluation(-1)],
        return_cvbooster=True,
    )
    best_iter = cv["cvbooster"].best_iteration
    # Compute real CV accuracy with sklearn StratifiedKFold
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for train_idx, val_idx in skf.split(X, y):
        m = lgb.train(best_params, lgb.Dataset(X[train_idx], label=y[train_idx]),
                      num_boost_round=best_iter, callbacks=[lgb.log_evaluation(-1)])
        preds = np.argmax(m.predict(X[val_idx]), axis=1)
        cv_scores.append(accuracy_score(y[val_idx], preds))
    cv_acc = float(np.mean(cv_scores))

    # Train final model
    model = lgb.train(
        best_params, ds,
        num_boost_round=best_iter,
        callbacks=[lgb.log_evaluation(-1)],
    )

    # Overfit gap
    train_pred  = np.argmax(model.predict(X), axis=1)
    train_acc   = np.mean(train_pred == y)
    overfit_gap = train_acc - cv_acc

    stats = {
        "specialist":    specialist,
        "pair":          pair,
        "cv_accuracy":   round(cv_acc, 4),
        "train_accuracy": round(train_acc, 4),
        "overfit_gap":   round(overfit_gap, 4),
        "best_iteration": best_iter,
        "n_features":    X.shape[1],
        "n_samples":     X.shape[0],
        "sprint":        11,
        "includes_mtf":  True,
    }

    logger.info(
        f"    ✓ {specialist}/{pair}: "
        f"CV={cv_acc:.3f}, gap={overfit_gap:.3f}, "
        f"iter={best_iter}, feat={X.shape[1]}"
    )
    return model, best_params, stats


def save_model(model, params, stats, specialist, pair) -> None:
    """Save model .pkl and params .json."""
    pair_clean = pair.replace("/", "_").lower()
    cfg = SPECIALISTS[specialist]

    pkl_path = MODELS_DIR / f"{cfg['model_prefix']}_{pair_clean}.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f)

    json_path = MODELS_DIR / f"{cfg['params_prefix']}_{pair_clean}.json"
    with open(json_path, "w") as f:
        json.dump({"params": params, "stats": stats}, f, indent=2)


async def main() -> None:
    from src.data.database import Database

    db = Database()
    await db.connect()

    logger.info("=" * 60)
    logger.info("SPRINT 11 — RETRAIN ALL 24 MODELS WITH MTF FEATURES")
    logger.info("=" * 60)

    backup_existing_models()

    results = {}
    t0 = time.time()

    for pair in TRADING_PAIRS:
        pair = pair.strip()
        logger.info(f"\n{'─'*60}")
        logger.info(f"PAIR: {pair}")
        logger.info(f"{'─'*60}")

        # Fetch all timeframes
        df_1h = await db.fetch_ohlcv(pair, "1h", limit=2000)
        df_4h = await db.fetch_ohlcv(pair, "4h", limit=500)
        df_1d_raw = await db.fetch_ohlcv(pair, "1d", limit=200)
        df_1d = df_1d_raw if (df_1d_raw is not None and not df_1d_raw.empty and len(df_1d_raw) >= 10) else None

        if df_1h is None or len(df_1h) < 200:
            logger.warning(f"Not enough 1h data for {pair} — skipping")
            continue

        logger.info(
            f"Data: 1h={len(df_1h)}, "
            f"4h={len(df_4h) if df_4h is not None else 0}, "
            f"1d={len(df_1d) if df_1d is not None else 'n/a'}"
        )

        labels = create_labels(df_1h)

        for specialist in SPECIALISTS:
            logger.info(f"\n  [{specialist.upper()}]")
            try:
                feats = build_full_features(specialist, df_1h, df_4h, df_1d)

                # Align — reset both to positional index to avoid mismatch
                n = min(len(feats), len(labels))
                feats  = feats.iloc[-n:].reset_index(drop=True)
                y_full = labels.iloc[-n:].reset_index(drop=True)

                valid = y_full.notna()
                X = feats[valid].values.astype(np.float32)
                y = y_full[valid].values.astype(int)

                if len(X) < 100:
                    logger.warning(f"    Not enough samples ({len(X)}) — skipping")
                    continue

                model, params, stats = tune_and_train(X, y, specialist, pair)
                save_model(model, params, stats, specialist, pair)
                results[f"{specialist}_{pair}"] = stats

            except Exception as e:
                logger.error(f"    ERROR in {specialist}/{pair}: {e}")
                import traceback; traceback.print_exc()

    await db.disconnect()

    # Summary
    elapsed = time.time() - t0
    logger.info(f"\n{'='*60}")
    logger.info(f"COMPLETE — {len(results)}/24 models in {elapsed/60:.1f} min")
    logger.info(f"{'='*60}")

    for k, s in sorted(results.items()):
        flag = " ⚠️" if s["overfit_gap"] > 0.10 else " ✅"
        logger.info(
            f"  {flag} {k}: CV={s['cv_accuracy']:.3f}, "
            f"gap={s['overfit_gap']:.3f}, feat={s['n_features']}"
        )

    outliers = [k for k, v in results.items() if v["overfit_gap"] > 0.10]
    if outliers:
        logger.warning(f"\nOutliers (gap > 0.10): {outliers}")
    else:
        logger.info("\n✅ All models under 0.10 overfit gap target")


if __name__ == "__main__":
    asyncio.run(main())
