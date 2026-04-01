"""
onchain_model.py — Models Layer
Specialist Model #6: On-Chain Model (final specialist).
Predicts direction using market-derived on-chain proxy features.
Location: src/models/onchain_model.py

Usage:
    python -m src.models.onchain_model           # train + tune
    python -m src.models.onchain_model --no-tune  # train only
"""

import logging, asyncio, os, sys, pickle, json
from typing import Optional
from dataclasses import dataclass

import numpy as np, pandas as pd, lightgbm as lgb, optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.models.onchain_features import OnChainFeatureEngineer
from src.data.database import Database

logger = logging.getLogger(__name__)
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")
LABEL_UP, LABEL_DOWN, LABEL_SIDE = "uptrend", "downtrend", "sideways"
FORWARD_CANDLES, TREND_THRESHOLD = 6, 0.008
N_CV_SPLITS, EARLY_STOP, N_TRIALS = 5, 20, 60

@dataclass
class OnChainSignal:
    symbol: str; direction: str; confidence: float
    funding_proxy: float; whale_activity: float; smart_money_flow: float
    stress_index: float; accumulation_score: float; invalidation_price: float

def create_labels(df):
    fr = (df["close"].shift(-FORWARD_CANDLES) - df["close"]) / df["close"]
    labels = pd.Series(LABEL_SIDE, index=df.index)
    labels[fr > TREND_THRESHOLD] = LABEL_UP
    labels[fr < -TREND_THRESHOLD] = LABEL_DOWN
    logger.info(f"Label distribution: {labels.value_counts().to_dict()}")
    return labels

class OnChainModel:
    def __init__(self):
        self.model, self.encoder = None, None
        self.feature_engineer = OnChainFeatureEngineer()
        self.feature_names = self.feature_engineer.get_feature_names()
        self.best_params = None
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _prepare_data(self, df):
        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        labels = create_labels(df_feat)
        df_feat, labels = df_feat.iloc[:-FORWARD_CANDLES], labels.iloc[:-FORWARD_CANDLES]
        valid = labels.notna()
        df_feat, labels = df_feat[valid], labels[valid]
        self.encoder = LabelEncoder()
        return df_feat[self.feature_names].values, self.encoder.fit_transform(labels.values), df_feat

    def tune(self, df):
        logger.info("Starting On-Chain Model tuning...")
        X, y, _ = self._prepare_data(df)
        logger.info(f"Tuning on {len(X)} samples, {X.shape[1]} features")
        def objective(trial):
            p = {"objective":"multiclass","num_class":3,"metric":"multi_logloss","verbose":-1,"n_jobs":-1,
                "learning_rate":trial.suggest_float("learning_rate",0.01,0.1,log=True),
                "num_leaves":trial.suggest_int("num_leaves",4,31),"max_depth":trial.suggest_int("max_depth",2,6),
                "min_data_in_leaf":trial.suggest_int("min_data_in_leaf",30,150),
                "feature_fraction":trial.suggest_float("feature_fraction",0.3,0.8),
                "bagging_fraction":trial.suggest_float("bagging_fraction",0.4,0.8),
                "bagging_freq":trial.suggest_int("bagging_freq",1,10),
                "lambda_l1":trial.suggest_float("lambda_l1",0.01,2.0,log=True),
                "lambda_l2":trial.suggest_float("lambda_l2",0.01,2.0,log=True),
                "min_gain_to_split":trial.suggest_float("min_gain_to_split",0.001,0.1,log=True)}
            scores = []
            for ti, vi in TimeSeriesSplit(n_splits=N_CV_SPLITS).split(X):
                b = lgb.train(p, lgb.Dataset(X[ti],label=y[ti]), num_boost_round=300,
                    valid_sets=[lgb.Dataset(X[vi],label=y[vi],reference=lgb.Dataset(X[ti],label=y[ti]))],
                    callbacks=[lgb.early_stopping(EARLY_STOP,verbose=False),lgb.log_evaluation(-1)])
                scores.append(accuracy_score(y[vi], np.argmax(b.predict(X[vi]),axis=1)))
            return float(np.mean(scores))
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
        self.best_params = study.best_params
        logger.info(f"Best CV accuracy: {study.best_value:.4f}")
        return self.best_params

    def train(self, df, params=None):
        logger.info("Starting On-Chain Model training...")
        X, y, _ = self._prepare_data(df)
        logger.info(f"Training on {len(X)} samples, {X.shape[1]} features, Classes: {list(self.encoder.classes_)}")
        lp = params or self.best_params or {"learning_rate":0.03,"num_leaves":10,"max_depth":3,"min_data_in_leaf":80,"feature_fraction":0.5,"bagging_fraction":0.6,"bagging_freq":5,"lambda_l1":0.5,"lambda_l2":0.5,"min_gain_to_split":0.05}
        fp = {"objective":"multiclass","num_class":3,"metric":"multi_logloss","verbose":-1,"n_jobs":-1,**lp}
        fs, bi = [], []
        for fold, (ti, vi) in enumerate(TimeSeriesSplit(n_splits=N_CV_SPLITS).split(X)):
            b = lgb.train(fp, lgb.Dataset(X[ti],label=y[ti]), num_boost_round=300,
                valid_sets=[lgb.Dataset(X[vi],label=y[vi],reference=lgb.Dataset(X[ti],label=y[ti]))],
                callbacks=[lgb.early_stopping(EARLY_STOP,verbose=False),lgb.log_evaluation(-1)])
            acc = accuracy_score(y[vi], np.argmax(b.predict(X[vi]),axis=1))
            fs.append(acc); bi.append(b.best_iteration)
            logger.info(f"Fold {fold+1}/{N_CV_SPLITS} accuracy: {acc:.4f} (iter={b.best_iteration})")
        mcv, abi = float(np.mean(fs)), int(np.mean(bi))
        logger.info(f"Mean CV: {mcv:.4f}, iters: {bi} → avg={abi}")
        self.model = lgb.train(fp, lgb.Dataset(X,label=y), num_boost_round=abi, callbacks=[lgb.log_evaluation(-1)])
        yp = np.argmax(self.model.predict(X),axis=1)
        fa = float(accuracy_score(y,yp)); gap = fa - mcv
        rpt = classification_report(y,yp,target_names=self.encoder.classes_,output_dict=True,zero_division=0)
        (logger.warning if gap>0.10 else logger.info)(f"{'⚠️ ' if gap>0.10 else '✅ '}Overfit gap: {gap:.3f} (final={fa:.3f}, cv={mcv:.3f})")
        return {"cv_accuracy":mcv,"final_accuracy":fa,"overfit_gap":gap,"fold_scores":fs,"best_iterations":bi,"avg_best_iteration":abi,"report":rpt}

    def predict(self, df):
        if not self.model: raise RuntimeError("Model not trained.")
        df_feat = self.feature_engineer.compute_all(df, dropna=True)
        if len(df_feat)==0: raise ValueError("Not enough data")
        latest = df_feat.iloc[-1]
        proba = self.model.predict(latest[self.feature_names].values.reshape(1,-1))[0]
        pc, conf = self.encoder.classes_[np.argmax(proba)], float(np.max(proba))
        price, atr = float(latest["close"]), float(latest["close"])*0.01
        inv = price-2*atr if pc==LABEL_UP else price+2*atr if pc==LABEL_DOWN else price-1.5*atr
        return OnChainSignal(symbol="UNKNOWN",direction=pc,confidence=conf,
            funding_proxy=float(latest["funding_proxy"]),whale_activity=float(latest["whale_activity_index"]),
            smart_money_flow=float(latest["smart_money_flow"]),stress_index=float(latest["stress_index"]),
            accumulation_score=float(latest["accumulation_score"]),invalidation_price=round(inv,2))

    def get_feature_importance(self):
        if not self.model: raise RuntimeError("Not trained.")
        return pd.DataFrame({"feature":self.feature_names,"importance":self.model.feature_importance(importance_type="gain")}).sort_values("importance",ascending=False)

    def save(self, symbol):
        p = os.path.join(MODEL_DIR, f"onchain_model_{symbol.replace('/','')}.pkl")
        with open(p,"wb") as f: pickle.dump({"model":self.model,"encoder":self.encoder,"params":self.best_params},f)
        logger.info(f"On-chain model saved to {p}"); return p

    def load(self, symbol):
        p = os.path.join(MODEL_DIR, f"onchain_model_{symbol.replace('/','')}.pkl")
        with open(p,"rb") as f: d = pickle.load(f)
        self.model,self.encoder,self.best_params = d["model"],d["encoder"],d.get("params")
        logger.info(f"On-chain model loaded from {p}")

async def main():
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
    do_tune = "--no-tune" not in sys.argv
    db = Database(); await db.connect()
    pairs, results = ["BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT"], []
    for pair in pairs:
        print(f"\n{'='*60}\n  {'Tuning + Training' if do_tune else 'Training'} On-Chain Model: {pair}\n{'='*60}")
        df = await db.fetch_ohlcv(pair, "1h", limit=2000)
        model = OnChainModel()
        if do_tune:
            bp = model.tune(df)
            print(f"\n  Best params:")
            for k,v in bp.items(): print(f"    {k:25s} {v:.4f}" if isinstance(v,float) else f"    {k:25s} {v}")
        m = model.train(df); model.save(pair)
        if model.best_params:
            with open(os.path.join(MODEL_DIR,f"onchain_params_{pair.replace('/','')}.json"),"w") as f:
                json.dump({"best_params":model.best_params,"cv_accuracy":m["cv_accuracy"]},f,indent=2)
        results.append({"pair":pair,"cv":m["cv_accuracy"],"final":m["final_accuracy"],"gap":m["overfit_gap"],"avg_iter":m["avg_best_iteration"]})
        s = "✅ OK" if m["overfit_gap"]<0.10 else "⚠️  High"
        print(f"\n  CV: {m['cv_accuracy']:.4f}  Final: {m['final_accuracy']:.4f}  Gap: {m['overfit_gap']:.4f} {s}  Iter: {m['avg_best_iteration']}")
        sig = model.predict(df); sig.symbol = pair
        print(f"\n  Signal: {sig.direction} conf={sig.confidence:.4f} funding={sig.funding_proxy:.4f} whale={sig.whale_activity:.3f} stress={sig.stress_index:.3f}")
        imp = model.get_feature_importance().head(5)
        print(f"\n  Top 5:"); [print(f"    {r['feature']:25s} {r['importance']:.0f}") for _,r in imp.iterrows()]
    print(f"\n{'='*60}\n  SPRINT 9 SUMMARY — ALL 6 SPECIALISTS TRAINED\n{'='*60}")
    print(f"  {'Pair':<12} {'CV':>8} {'Gap':>8} {'Iter':>5} {'Status':>8}\n  {'-'*44}")
    for r in results: print(f"  {r['pair']:<12} {r['cv']:>8.4f} {r['gap']:>8.4f} {r['avg_iter']:>5} {'✅' if r['gap']<0.10 else '⚠️':>8}")
    print("\n✅ Sprint 9 complete — ALL 6 SPECIALISTS NOW TRAINED"); await db.disconnect()

if __name__ == "__main__": asyncio.run(main())