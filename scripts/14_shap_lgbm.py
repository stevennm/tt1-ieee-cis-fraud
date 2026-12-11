"""SHAP sobre LightGBM (modelo top). Sobrescribe figs/10 y 11 + shap_ranking.csv."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
import lightgbm as lgb
import shap

import importlib.util
spec = importlib.util.spec_from_file_location("train05", Path(__file__).parent / "05_train.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
OUT  = ROOT / "output"; FIG = OUT / "figs"; FIG.mkdir(exist_ok=True, parents=True)
SEED = 42
SHAP_SAMPLE = 5000

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    df = t.load_data()
    X, y = t.preprocess(df, use_v=True)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()
    log(f"train={Xtr.shape} val={Xva.shape}")

    clf = lgb.LGBMClassifier(
        n_estimators=400, max_depth=-1, num_leaves=128,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=30, reg_lambda=1.0,
        scale_pos_weight=pos_w, n_jobs=-1, random_state=SEED, verbose=-1,
    )
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.log_evaluation(0)])
    prob = clf.predict_proba(Xva)[:, 1]
    log(f"val PR-AUC = {average_precision_score(yva, prob):.4f}")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xva), size=min(SHAP_SAMPLE, len(Xva)), replace=False)
    Xs = Xva.iloc[idx]; ys = yva[idx]; probs = prob[idx]

    log("computing SHAP values ...")
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xs)
    if isinstance(sv, list): sv = sv[1]

    mean_abs = np.abs(sv).mean(axis=0)
    rank = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": mean_abs})
    rank = rank.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    rank.to_csv(OUT / "shap_ranking.csv", index=False)
    top20 = rank.head(20)
    log(f"top20:\n{top20}")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top20["feature"][::-1], top20["mean_abs_shap"][::-1], color="#2563eb")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top-20 features (SHAP global)")
    plt.tight_layout(); plt.savefig(FIG / "10_shap_top20.png", dpi=140); plt.close()

    fp_mask = (probs >= 0.5) & (ys == 0)
    log(f"FPs in sample: {fp_mask.sum()}")
    if fp_mask.sum() > 5:
        sv_fp = sv[fp_mask]
        mean_abs_fp = np.abs(sv_fp).mean(axis=0)
        rank_fp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap_fp": mean_abs_fp})
        rank_fp = rank_fp.sort_values("mean_abs_shap_fp", ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(rank_fp["feature"][::-1], rank_fp["mean_abs_shap_fp"][::-1], color="#dc2626")
        ax.set_xlabel("Mean |SHAP value| (subgrupo)")
        ax.set_title(f"Top-20 features en falsos positivos (n={int(fp_mask.sum())})")
        plt.tight_layout(); plt.savefig(FIG / "11_shap_fp.png", dpi=140); plt.close()

    with open(OUT / "shap_meta.json", "w") as f:
        json.dump({"model": "lightgbm", "sample_size": SHAP_SAMPLE,
                   "val_pr_auc": float(average_precision_score(yva, prob)),
                   "n_fp_in_sample": int(fp_mask.sum())}, f, indent=2)
    log("DONE.")

if __name__ == "__main__":
    main()
