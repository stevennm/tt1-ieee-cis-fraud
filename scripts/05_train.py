"""Trains baseline + RF + XGBoost on IEEE-CIS with stratified k-fold.
Saves per-fold metrics to output/results.json.

MVP choices to keep runtime tractable:
- k=3 (not k=5) stratified cv
- All 590k rows, all 51 interpretable + 339 V* cols (390 total features)
- XGBoost = main model (NaN native), LogReg + RandomForest as baselines (require imputation)
- Metrics per fold: PR-AUC, ROC-AUC, F1@0.5, recall@precision>=0.9
"""
from __future__ import annotations
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             f1_score, precision_recall_curve)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
DATA = ROOT / "data"
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

K = 3
SEED = 42
PRECISION_TARGET = 0.90

INTERPRETABLE_COLS = [
    "TransactionAmt", "TransactionDT", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
    *[f"C{i}" for i in range(1, 15)],
    *[f"M{i}" for i in range(1, 10)],
]
ID_COLS = ["DeviceType", "DeviceInfo", "id_15", "id_28", "id_29", "id_30",
           "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
V_COLS = [f"V{i}" for i in range(1, 340)]

CAT_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
            *[f"M{i}" for i in range(1, 10)],
            "DeviceType", "DeviceInfo", "id_15", "id_28", "id_29", "id_30",
            "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    log("Loading transaction + identity ...")
    tx = pd.read_csv(DATA / "train_transaction.csv")
    idn = pd.read_csv(DATA / "train_identity.csv")
    log(f"  tx={tx.shape}, identity={idn.shape}")
    df = tx.merge(idn, on="TransactionID", how="left")
    log(f"  merged={df.shape}, fraud_rate={df['isFraud'].mean():.4f}")
    return df


def preprocess(df: pd.DataFrame, use_v: bool = True):
    """Returns (X, y). Categorical -> frequency encoding. NaN preserved."""
    feature_cols = INTERPRETABLE_COLS + ID_COLS
    if use_v:
        feature_cols = feature_cols + V_COLS
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df["isFraud"].values.astype(np.int8)

    log(f"  encoding {sum(c in CAT_COLS for c in feature_cols)} categorical cols (frequency encoding) ...")
    for c in feature_cols:
        if c in CAT_COLS:
            freq = X[c].value_counts(dropna=False, normalize=True)
            X[c] = X[c].map(freq).astype(np.float32)

    # downcast to float32 to halve memory
    for c in X.columns:
        if X[c].dtype == "float64":
            X[c] = X[c].astype(np.float32)
        elif X[c].dtype == "int64":
            X[c] = X[c].astype(np.float32)

    log(f"  X shape={X.shape}, dtypes unique={X.dtypes.unique()}")
    return X, y


def metrics(y_true, y_score) -> dict:
    pr_auc = float(average_precision_score(y_true, y_score))
    roc    = float(roc_auc_score(y_true, y_score))
    y_pred = (y_score >= 0.5).astype(int)
    f1 = float(f1_score(y_true, y_pred))
    # recall at precision >= target
    p, r, thr = precision_recall_curve(y_true, y_score)
    mask = p >= PRECISION_TARGET
    rec_at_p = float(r[mask].max()) if mask.any() else 0.0
    return {"pr_auc": pr_auc, "roc_auc": roc, "f1": f1,
            f"recall_at_p{int(PRECISION_TARGET*100)}": rec_at_p}


def cv_xgb(X, y, name="xgb"):
    log(f"=== {name}: {K}-fold xgboost ===")
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    pos_weight = (y == 0).sum() / (y == 1).sum()
    folds = []
    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y[tr], y[te]
        clf = xgb.XGBClassifier(
            n_estimators=400, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            tree_method="hist", n_jobs=-1, eval_metric="aucpr",
            random_state=SEED,
        )
        clf.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
        prob = clf.predict_proba(Xte)[:, 1]
        m = metrics(yte, prob)
        m["fold"] = i
        m["seconds"] = round(time.time() - t0, 1)
        folds.append(m)
        log(f"  fold{i}: PR-AUC={m['pr_auc']:.4f}  ROC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.3f}  rec@p90={m['recall_at_p90']:.3f}  ({m['seconds']}s)")
    return folds


def cv_logreg(X, y, name="logreg"):
    log(f"=== {name}: {K}-fold logistic regression (median imputation + scaling) ===")
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    folds = []
    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
        med = Xtr.median()
        Xtr = Xtr.fillna(med)
        Xte = Xte.fillna(med)
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        ytr, yte = y[tr], y[te]
        clf = LogisticRegression(
            class_weight="balanced", max_iter=200, solver="saga",
            n_jobs=-1, random_state=SEED, C=0.5,
        )
        clf.fit(Xtr_s, ytr)
        prob = clf.predict_proba(Xte_s)[:, 1]
        m = metrics(yte, prob)
        m["fold"] = i
        m["seconds"] = round(time.time() - t0, 1)
        folds.append(m)
        log(f"  fold{i}: PR-AUC={m['pr_auc']:.4f}  ROC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.3f}  rec@p90={m['recall_at_p90']:.3f}  ({m['seconds']}s)")
    return folds


def cv_rf(X, y, name="rf"):
    log(f"=== {name}: {K}-fold random forest (median imputation) ===")
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    folds = []
    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
        med = Xtr.median()
        Xtr = Xtr.fillna(med)
        Xte = Xte.fillna(med)
        ytr, yte = y[tr], y[te]
        clf = RandomForestClassifier(
            n_estimators=150, max_depth=18, min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
        )
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(Xte)[:, 1]
        m = metrics(yte, prob)
        m["fold"] = i
        m["seconds"] = round(time.time() - t0, 1)
        folds.append(m)
        log(f"  fold{i}: PR-AUC={m['pr_auc']:.4f}  ROC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.3f}  rec@p90={m['recall_at_p90']:.3f}  ({m['seconds']}s)")
    return folds


def summary(folds):
    keys = ["pr_auc", "roc_auc", "f1", f"recall_at_p{int(PRECISION_TARGET*100)}"]
    return {k: {"mean": float(np.mean([f[k] for f in folds])),
                "std":  float(np.std([f[k] for f in folds]))} for k in keys}


def main():
    df = load_data()
    log("Preprocessing (with V*) ...")
    X, y = preprocess(df, use_v=True)

    results = {"k": K, "n_rows": int(len(y)), "n_features": int(X.shape[1]),
               "fraud_rate": float(y.mean()), "precision_target": PRECISION_TARGET,
               "models": {}}

    for name, fn in [("logreg", cv_logreg), ("rf", cv_rf), ("xgboost", cv_xgb)]:
        try:
            folds = fn(X, y, name)
            results["models"][name] = {"folds": folds, "summary": summary(folds)}
        except Exception as e:
            log(f"!! {name} FAILED: {e!r}")
            results["models"][name] = {"error": repr(e)}
        # save incrementally
        with open(OUT / "results.json", "w") as f:
            json.dump(results, f, indent=2)
        log(f"  saved partial results -> output/results.json")

    log("DONE.")


if __name__ == "__main__":
    main()
