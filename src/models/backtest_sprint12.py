"""
Backtest — Sprint 12
=====================
Evaluates all 6 specialist models on historical BTC/USDT data.
Runs predictions on every bar, compares to actual outcomes.
No live data needed — uses what's already in TimescaleDB.

Run: python -m src.models.backtest_sprint12
     python -m src.models.backtest_sprint12 --pair ETH/USDT
     python -m src.models.backtest_sprint12 --all
"""

import asyncio
import sys
import os
import pickle
import argparse
import importlib
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.data.database import Database
from src.models.multi_timeframe_features import compute_multi_timeframe_features
from src.models.real_features import compute_real_features
from src.models.retrain_combined import SPECIALISTS

# ── Config ────────────────────────────────────────────────────
MODEL_DIR      = Path(__file__).resolve().parent.parent.parent / "models"
FORWARD        = 6       # candles ahead (must match training)
THRESHOLD      = 0.004   # label threshold (must match training)
STEP           = 4       # predict every N bars (speeds up backtest)
MIN_BARS       = 100     # minimum bars before first prediction
TRADING_PAIRS  = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

LABEL_MAP   = {0: "downtrend", 1: "sideways", 2: "uptrend"}
REVERSE_MAP = {"downtrend": 0, "sideways": 1, "uptrend": 2}


def load_booster(spec_name: str, pair: str):
    """Load raw LightGBM booster from disk."""
    config = SPECIALISTS[spec_name]
    symbol = pair.replace("/", "")
    path = MODEL_DIR / f"{config['model_prefix']}_{symbol}.pkl"
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["model"] if isinstance(obj, dict) else obj


def make_labels(df: pd.DataFrame) -> pd.Series:
    """Reproduce exact label logic from retrain_combined.py."""
    future_return = (df["close"].shift(-FORWARD) - df["close"]) / df["close"]
    labels = pd.Series(1, index=df.index)  # 1 = sideways default
    labels[future_return >  THRESHOLD] = 2  # uptrend
    labels[future_return < -THRESHOLD] = 0  # downtrend
    return labels


def build_features(spec_name: str, df_1h: pd.DataFrame,
                   df_4h: pd.DataFrame, df_1d: pd.DataFrame,
                   real_data: dict, pair: str) -> pd.DataFrame:
    """Build combined features matching retrain_combined.py exactly."""
    config = SPECIALISTS[spec_name]
    module = importlib.import_module(config["module"])
    fe = getattr(module, config["class_name"])()
    spec_feat = fe.compute_all(df_1h, dropna=False)
    mtf_feat  = compute_multi_timeframe_features(df_1h, df_4h, df_1d)
    real_feat = compute_real_features(real_data, df_1h, pair)

    dfs = [d for d in [spec_feat, mtf_feat, real_feat] if not d.empty]
    min_len = min(len(d) for d in dfs)
    combined = pd.concat(
        [d.iloc[-min_len:].reset_index(drop=True) for d in dfs], axis=1
    )
    return combined.fillna(0.0).replace([np.inf, -np.inf], 0.0)


def backtest_specialist(spec_name: str, pair: str,
                        df_1h: pd.DataFrame, df_4h: pd.DataFrame,
                        df_1d: pd.DataFrame, real_data: dict) -> dict:
    """
    Run backtest for one specialist on one pair.
    Predicts every STEP bars from MIN_BARS onwards.
    """
    booster = load_booster(spec_name, pair)
    labels  = make_labels(df_1h)
    features = build_features(spec_name, df_1h, df_4h, df_1d, real_data, pair)

    min_len = min(len(features), len(labels))
    features = features.iloc[-min_len:].reset_index(drop=True)
    labels   = labels.iloc[-min_len:].reset_index(drop=True)

    results = []
    indices  = range(MIN_BARS, min_len - FORWARD, STEP)

    for i in indices:
        X    = features.iloc[i:i+1].values.astype(float)
        probs = booster.predict(X)[0]
        pred  = int(np.argmax(probs))
        conf  = float(probs[pred])
        actual = int(labels.iloc[i])
        if pd.isna(actual):
            continue
        results.append({
            "pred":   pred,
            "actual": actual,
            "conf":   conf,
            "probs":  probs,
            "correct": pred == actual,
        })

    if not results:
        return {}

    df_r = pd.DataFrame(results)

    # ── Overall accuracy ──────────────────────────────────────
    accuracy = df_r["correct"].mean()

    # ── Per-class accuracy ────────────────────────────────────
    class_acc = {}
    for cls in range(3):
        mask = df_r["actual"] == cls
        if mask.sum() > 0:
            class_acc[LABEL_MAP[cls]] = df_r[mask]["correct"].mean()

    # ── Accuracy by confidence bucket ─────────────────────────
    buckets = {}
    for lo, hi in [(0.3, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)]:
        mask = (df_r["conf"] >= lo) & (df_r["conf"] < hi)
        if mask.sum() >= 5:
            buckets[f"{lo:.0%}-{hi:.0%}"] = {
                "accuracy": df_r[mask]["correct"].mean(),
                "count":    int(mask.sum()),
            }

    # ── Prediction distribution ───────────────────────────────
    pred_dist  = df_r["pred"].value_counts().to_dict()
    actual_dist = df_r["actual"].value_counts().to_dict()

    return {
        "specialist":    spec_name,
        "pair":          pair,
        "n_predictions": len(df_r),
        "accuracy":      round(accuracy, 4),
        "class_accuracy": {k: round(v, 4) for k, v in class_acc.items()},
        "conf_buckets":  buckets,
        "pred_dist":     {LABEL_MAP.get(k, k): v for k, v in pred_dist.items()},
        "actual_dist":   {LABEL_MAP.get(k, k): v for k, v in actual_dist.items()},
        "avg_confidence": round(df_r["conf"].mean(), 4),
    }


def print_results(results: list[dict]):
    """Print a clean summary table."""
    print(f"\n{'='*70}")
    print(f"  BACKTEST RESULTS")
    print(f"{'='*70}")

    # Header
    print(f"\n{'Specialist':12s} {'Pair':10s} {'Acc':>6s} {'Down':>6s} "
          f"{'Side':>6s} {'Up':>6s} {'AvgConf':>8s} {'N':>6s}")
    print("-" * 70)

    all_acc = []
    for r in sorted(results, key=lambda x: (x["pair"], x["specialist"])):
        acc   = r["accuracy"]
        ca    = r["class_accuracy"]
        dn    = ca.get("downtrend", 0)
        sw    = ca.get("sideways", 0)
        up    = ca.get("uptrend", 0)
        aconf = r["avg_confidence"]
        n     = r["n_predictions"]
        all_acc.append(acc)
        print(f"{r['specialist']:12s} {r['pair']:10s} {acc:6.1%} "
              f"{dn:6.1%} {sw:6.1%} {up:6.1%} {aconf:8.3f} {n:6d}")

    print("-" * 70)
    print(f"{'AVERAGE':12s} {'':10s} {np.mean(all_acc):6.1%}")

    # Confidence bucket analysis for BTC trend model
    print(f"\n{'='*70}")
    print(f"  CONFIDENCE BUCKET ANALYSIS (BTC/USDT — trend)")
    print(f"{'='*70}")
    btc_trend = next((r for r in results
                      if r["pair"] == "BTC/USDT" and r["specialist"] == "trend"), None)
    if btc_trend:
        print(f"\n  {'Conf range':12s} {'Accuracy':>10s} {'Count':>8s}")
        print("  " + "-" * 32)
        for bucket, stats in btc_trend["conf_buckets"].items():
            print(f"  {bucket:12s} {stats['accuracy']:10.1%} {stats['count']:8d}")

        print(f"\n  Prediction distribution:")
        for label, count in btc_trend["pred_dist"].items():
            total = btc_trend["n_predictions"]
            print(f"    {label:12s}: {count:4d} ({count/total:.0%})")
        print(f"\n  Actual distribution:")
        for label, count in btc_trend["actual_dist"].items():
            total = btc_trend["n_predictions"]
            print(f"    {label:12s}: {count:4d} ({count/total:.0%})")

    # Key insight
    print(f"\n{'='*70}")
    avg = np.mean(all_acc)
    if avg > 0.50:
        print(f"  ✅ Models above random (33% baseline) — avg accuracy {avg:.1%}")
    else:
        print(f"  ⚠️  Models near random — avg accuracy {avg:.1%} (baseline 33%)")

    # Check if high-confidence predictions are better
    all_high_conf = []
    for r in results:
        for bucket, stats in r["conf_buckets"].items():
            if "70%" in bucket or "80%" in bucket:
                all_high_conf.append(stats["accuracy"])
    if all_high_conf:
        print(f"  High-confidence (>70%) accuracy: {np.mean(all_high_conf):.1%}")
    print(f"{'='*70}\n")


async def run_backtest(pairs: list[str]):
    """Main backtest loop."""
    db = Database()
    await db.connect()

    all_results = []

    for pair in pairs:
        print(f"\nFetching data for {pair}...")
        df_1h_all = await db.fetch_ohlcv(pair, "1h", limit=2119)
        df_1h = df_1h_all  # full data for backtest window
        df_4h = await db.fetch_ohlcv(pair, "4h", limit=500)
        df_1d = await db.fetch_ohlcv(pair, "1d", limit=100)
        print(f"  1h={len(df_1h)}, 4h={len(df_4h)}, 1d={len(df_1d)} rows")

        # Use zeros for real data in backtest (same as if unavailable)
        # This avoids fetching live data for historical evaluation
        real_data = {
            "funding_rates": None,
            "open_interest": None,
            "fear_greed":    None,
            "global_market": None,
            "btc_hashrate":  None,
        }

        for spec_name in SPECIALISTS:
            print(f"  Backtesting {spec_name}...", end=" ", flush=True)
            try:
                result = backtest_specialist(
                    spec_name, pair, df_1h, df_4h, df_1d, real_data
                )
                if result:
                    all_results.append(result)
                    print(f"acc={result['accuracy']:.1%}")
                else:
                    print("skipped")
            except FileNotFoundError:
                print("no model")
            except Exception as e:
                print(f"error: {e}")

    await db.disconnect()
    print_results(all_results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=str, default="BTC/USDT")
    parser.add_argument("--all",  action="store_true")
    args = parser.parse_args()

    pairs = TRADING_PAIRS if args.all else [args.pair]
    asyncio.run(run_backtest(pairs))


if __name__ == "__main__":
    main()

async def run_oos_backtest(pairs: list[str], train_bars: int = 1500):
    """
    Out-of-sample backtest: test only on bars the model never saw.
    Models must have been trained with --train-limit=train_bars.
    """
    db = Database()
    await db.connect()
    all_results = []

    for pair in pairs:
        print(f"\nFetching ALL data for {pair}...")
        df_1h = await db.fetch_ohlcv(pair, "1h", limit=2119)
        df_4h = await db.fetch_ohlcv(pair, "4h", limit=500)
        df_1d = await db.fetch_ohlcv(pair, "1d", limit=100)

        # Only test on bars the model never trained on
        test_df = df_1h.iloc[train_bars:].reset_index(drop=True)
        print(f"  Total bars: {len(df_1h)}, Train: {train_bars}, "
              f"Test (unseen): {len(test_df)}")

        real_data = {k: None for k in
                     ["funding_rates","open_interest","fear_greed",
                      "global_market","btc_hashrate"]}

        for spec_name in SPECIALISTS:
            print(f"  OOS backtest {spec_name}...", end=" ", flush=True)
            try:
                result = backtest_specialist(
                    spec_name, pair, test_df, df_4h, df_1d, real_data
                )
                if result:
                    all_results.append(result)
                    print(f"acc={result['accuracy']:.1%} n={result['n_predictions']}")
                else:
                    print("skipped")
            except FileNotFoundError:
                print("no model")
            except Exception as e:
                print(f"error: {e}")

    await db.disconnect()
    print_results(all_results)
