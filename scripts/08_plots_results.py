"""Plots de resultados consumiendo output/results.json + output/experiment_v.json.
- 12_model_compare.png : bar PR-AUC/ROC/F1/rec@p90 por modelo
- 13_experiment_v.png  : with vs without V* (XGB)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
OUT  = ROOT / "output"
FIG  = OUT / "figs"; FIG.mkdir(exist_ok=True, parents=True)


def model_compare():
    with open(OUT / "results.json") as f:
        r = json.load(f)
    models = list(r["models"].keys())
    metrics = ["pr_auc", "roc_auc", "f1"]
    means = {m: [r["models"][mod]["summary"][m]["mean"] for mod in models] for m in metrics}
    stds  = {m: [r["models"][mod]["summary"][m]["std"]  for mod in models] for m in metrics}

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2563eb", "#16a34a", "#f59e0b"]
    labels = ["PR-AUC", "ROC-AUC", "F1 (umbral 0,5)"]
    for i, (m, lab, c) in enumerate(zip(metrics, labels, colors)):
        ax.bar(x + (i - 1) * w, means[m], w, yerr=stds[m], label=lab, color=c, capsize=3)
        for j, v in enumerate(means[m]):
            ax.text(x[j] + (i - 1) * w, v + 0.01, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8)
    nice = {"logreg": "Regresión\nlogística", "rf": "Random\nForest",
            "xgboost": "XGBoost", "lightgbm": "LightGBM"}
    ax.set_xticks(x); ax.set_xticklabels([nice.get(m, m) for m in models])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor de la métrica (media de 3 particiones)")
    ax.set_xlabel("Modelo")
    ax.set_title("Comparativa de modelos — IEEE-CIS (k=3, las 390 variables)")
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "12_model_compare.png", dpi=140)
    plt.close()
    print(f"saved {FIG/'12_model_compare.png'}")


def experiment_v():
    path = OUT / "experiment_v.json"
    if not path.exists():
        print("experiment_v.json no existe todavia, salteo")
        return
    with open(path) as f:
        r = json.load(f)
    tags = ["with_v", "without_v"]
    if not all(t in r["experiments"] for t in tags):
        print("experiment_v incompleto")
        return
    metrics = ["pr_auc", "roc_auc", "f1"]
    labels = ["PR-AUC", "ROC-AUC", "F1 (umbral 0,5)"]
    a = [r["experiments"]["with_v"]["summary"][m]["mean"] for m in metrics]
    b = [r["experiments"]["without_v"]["summary"][m]["mean"] for m in metrics]
    sa = [r["experiments"]["with_v"]["summary"][m]["std"] for m in metrics]
    sb = [r["experiments"]["without_v"]["summary"][m]["std"] for m in metrics]

    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, a, w, yerr=sa, label=f"con V* ({r['experiments']['with_v']['n_features']} variables)",
           color="#2563eb", capsize=4)
    ax.bar(x + w/2, b, w, yerr=sb, label=f"sin V* ({r['experiments']['without_v']['n_features']} variables)",
           color="#94a3b8", capsize=4)
    for i, (va, vb) in enumerate(zip(a, b)):
        ax.text(i - w/2, va + 0.01, f"{va:.2f}".replace(".", ","), ha="center", fontsize=8)
        ax.text(i + w/2, vb + 0.01, f"{vb:.2f}".replace(".", ","), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor de la métrica (media de 3 particiones)")
    ax.set_xlabel("Métrica")
    ax.set_title("Aporte de las variables anónimas V* — LightGBM")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "13_experiment_v.png", dpi=140)
    plt.close()
    print(f"saved {FIG/'13_experiment_v.png'}")


if __name__ == "__main__":
    model_compare()
    experiment_v()
