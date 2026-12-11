"""Train LightGBM stratified k=3 — agrega resultado a output/results.json."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             f1_score, precision_recall_curve)
import lightgbm as lgb

import importlib.util
spec = importlib.util.spec_from_file_location("train05", Path(__file__).parent / "05_train.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
OUT  = ROOT / "output"

K = 3
SEED = 42

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def metrics(y_true, y_score):
    pr_auc = float(average_precision_score(y_true, y_score))
    roc    = float(roc_auc_score(y_true, y_score))
    y_pred = (y_score >= 0.5).astype(int)
    f1 = float(f1_score(y_true, y_pred))
    p, r, _ = precision_recall_curve(y_true, y_score)
    mask = p >= 0.9
    rec_at_p = float(r[mask].max()) if mask.any() else 0.0
    return {"pr_auc": pr_auc, "roc_auc": roc, "f1": f1, "recall_at_p90": rec_at_p}


def main():
    df = t.load_data()
    X, y = t.preprocess(df, use_v=True)

    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    pos_w = (y == 0).sum() / (y == 1).sum()
    folds = []
    log(f"=== lightgbm: {K}-fold ===")
    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y[tr], y[te]
        clf = lgb.LGBMClassifier(
            n_estimators=400, max_depth=-1, num_leaves=128,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=30, reg_lambda=1.0,
            scale_pos_weight=pos_w, n_jobs=-1, random_state=SEED, verbose=-1,
        )
        clf.fit(Xtr, ytr, eval_set=[(Xte, yte)], callbacks=[lgb.log_evaluation(0)])
        prob = clf.predict_proba(Xte)[:, 1]
        m = metrics(yte, prob)
        m["fold"] = i
        m["seconds"] = round(time.time() - t0, 1)
        folds.append(m)
        log(f"  fold{i}: PR-AUC={m['pr_auc']:.4f}  ROC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.3f}  ({m['seconds']}s)")

    summary_keys = ["pr_auc", "roc_auc", "f1", "recall_at_p90"]
    summary = {k: {"mean": float(np.mean([f[k] for f in folds])),
                   "std":  float(np.std([f[k] for f in folds]))} for k in summary_keys}

    with open(OUT / "results.json") as f:
        R = json.load(f)
    R["models"]["lightgbm"] = {"folds": folds, "summary": summary}
    with open(OUT / "results.json", "w") as f:
        json.dump(R, f, indent=2)
    log(f"merged into {OUT/'results.json'}")
    log("DONE.")


if __name__ == "__main__":
    main()
