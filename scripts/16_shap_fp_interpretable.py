"""SHAP de falsos positivos sobre LightGBM entrenado SOLO con las 51 variables
interpretables (sin V*). El análisis de falsos positivos se hace sobre este modelo
porque es el que el trabajo propone para despliegue (ver sección 4.4 del PDF).

Salidas:
  output/figs/16_shap_fp_nov.png      ranking SHAP de FP, modelo sin V*
  output/shap_fp_nov_ranking.csv      ranking completo (global y FP)
  output/shap_meta_nov.json           metadata de la corrida
"""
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
    X, y = t.preprocess(df, use_v=False)          # <-- sin V*
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()
    log(f"train={Xtr.shape} val={Xva.shape} (sin V*)")

    clf = lgb.LGBMClassifier(
        n_estimators=400, max_depth=-1, num_leaves=128,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=30, reg_lambda=1.0,
        scale_pos_weight=pos_w, n_jobs=-1, random_state=SEED, verbose=-1,
    )
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.log_evaluation(0)])
    prob = clf.predict_proba(Xva)[:, 1]
    val_pr = float(average_precision_score(yva, prob))
    log(f"val PR-AUC = {val_pr:.4f}")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xva), size=min(SHAP_SAMPLE, len(Xva)), replace=False)
    Xs = Xva.iloc[idx]; ys = yva[idx]; probs = prob[idx]

    log("computing SHAP values ...")
    sv = shap.TreeExplainer(clf).shap_values(Xs)
    if isinstance(sv, list): sv = sv[1]

    glob = np.abs(sv).mean(axis=0)
    fp_mask = (probs >= 0.5) & (ys == 0)
    n_fp = int(fp_mask.sum())
    log(f"FPs in sample: {n_fp}")
    fp = np.abs(sv[fp_mask]).mean(axis=0) if n_fp > 5 else np.zeros_like(glob)

    rank = pd.DataFrame({"feature": Xs.columns,
                         "mean_abs_shap_global": glob,
                         "mean_abs_shap_fp": fp})
    rank = rank.sort_values("mean_abs_shap_fp", ascending=False).reset_index(drop=True)
    rank.to_csv(OUT / "shap_fp_nov_ranking.csv", index=False)
    log(f"top20 FP:\n{rank.head(20)}")

    top20 = rank.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top20["feature"][::-1], top20["mean_abs_shap_fp"][::-1], color="#dc2626")
    ax.set_xlabel("Mean |SHAP value| (subgrupo)")
    ax.set_title(f"Top-20 en falsos positivos — modelo sin V* (n={n_fp})")
    plt.tight_layout(); plt.savefig(FIG / "16_shap_fp_nov.png", dpi=140); plt.close()

    with open(OUT / "shap_meta_nov.json", "w") as f:
        json.dump({"model": "lightgbm_sin_v", "n_features": int(X.shape[1]),
                   "sample_size": SHAP_SAMPLE, "val_pr_auc": val_pr,
                   "n_fp_in_sample": n_fp,
                   "top10_fp": top20["feature"].head(10).tolist()}, f, indent=2)
    log("DONE.")

if __name__ == "__main__":
    main()
