"""Regenera las figuras SHAP del E4 con títulos y ejes en castellano.

No reentrena nada: lee los rankings ya calculados por los scripts 14 y 16 y
vuelve a dibujar. Sobrescribe:
  output/figs/10_shap_top20.png    ranking global, modelo completo (script 14)
  output/figs/16_shap_fp_nov.png   falsos positivos, modelo sin V* (script 16)
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
OUT, FIG = ROOT / "output", ROOT / "output" / "figs"

def barh(labels, values, color, title, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(labels[::-1], values[::-1], color=color)
    ax.set_xlabel("Contribución SHAP media (valor absoluto)")
    ax.set_ylabel("Variable")
    ax.set_title(title, fontweight="bold", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    print("ok ->", path.name)

# Figura 7 del E4: ranking global sobre el modelo completo
g = pd.read_csv(OUT / "shap_ranking.csv").head(20)
barh(g["feature"].tolist(), g["mean_abs_shap"].tolist(), "#2563eb",
     "Las 20 variables de mayor contribución SHAP — modelo completo",
     FIG / "10_shap_top20.png")

# Figura 8 del E4: falsos positivos sobre el modelo sin variables anónimas
meta = json.load(open(OUT / "shap_meta_nov.json", encoding="utf-8"))
f = pd.read_csv(OUT / "shap_fp_nov_ranking.csv").head(20)
barh(f["feature"].tolist(), f["mean_abs_shap_fp"].tolist(), "#dc2626",
     f"Contribución SHAP en falsos positivos — modelo sin V* "
     f"(n = {meta['n_fp_in_sample']})",
     FIG / "16_shap_fp_nov.png")
