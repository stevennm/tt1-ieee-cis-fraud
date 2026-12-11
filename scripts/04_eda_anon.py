"""EDA — variables anonimizadas (V1-V339 + id_01-id_27).
Genera plots agregados: missingness por bloque, PCA, MI vs isFraud, fraud rate por deciles.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer

DATA  = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\data")
PLOTS = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\plots")
OUT   = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\output")
PLOTS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="paper")
PALETTE = {"legit": "#2E86AB", "fraud": "#E94F37"}

V_COLS  = [f"V{i}" for i in range(1, 340)]
ID_NUM  = [f"id_{i:02d}" for i in range(1, 12)]  # numéricos id_01-id_11

print("Loading transactions (isFraud + V*)...")
tx = pd.read_csv(DATA / "train_transaction.csv",
                 usecols=["TransactionID", "isFraud"] + V_COLS)
print(f"  shape: {tx.shape}")

print("Loading identity numericos...")
ide = pd.read_csv(DATA / "train_identity.csv",
                  usecols=["TransactionID"] + ID_NUM)
print(f"  shape: {ide.shape}")

df = tx.merge(ide, on="TransactionID", how="left")
print(f"  merged: {df.shape}")

y = df["isFraud"].values
X_v  = df[V_COLS].astype(np.float32)
X_id = df[ID_NUM].astype(np.float32)

# ── PLOT 9: Missingness por bloque V* ────────────────────────────────────────
# agrupar V* por patrones de missing similar (firma binaria)
print("\nComputing missing signatures for V*...")
miss_v = X_v.isna()
sig = miss_v.iloc[:50000].T.astype(int).astype(str).agg("".join, axis=1)
groups = sig.groupby(sig).groups
block_sizes = sorted([(len(cols), list(cols)) for cols in groups.values()],
                     key=lambda x: -x[0])
print(f"  {len(block_sizes)} bloques de missing distintos en V*")

block_summary = []
for i, (n_cols, cols) in enumerate(block_sizes[:15]):
    cols = list(cols)
    miss_pct = miss_v[cols].mean().mean() * 100
    block_summary.append({"block": i+1, "n_cols": n_cols, "miss_pct": miss_pct,
                          "first": cols[0], "last": cols[-1]})

bs_df = pd.DataFrame(block_summary)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(range(len(bs_df)), bs_df["miss_pct"],
               color=["#E94F37" if v > 50 else "#F2A65A" if v > 20 else "#5DA9E9"
                      for v in bs_df["miss_pct"]])
labels = [f"B{r['block']} · {r['n_cols']} cols ({r['first']}–{r['last']})"
          for _, r in bs_df.iterrows()]
ax.set_yticks(range(len(bs_df)))
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("% promedio de valores ausentes dentro del bloque")
ax.set_title("Bloques de variables V* agrupados por patrón de valores ausentes",
             fontweight="bold", fontsize=11)
ax.axvline(50, color="gray", linestyle="--", linewidth=0.7)
plt.tight_layout()
plt.savefig(PLOTS / "09_v_missing_blocks.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 10: PCA varianza explicada acumulada ────────────────────────────────
sample = df.sample(n=100_000, random_state=42)

print("\nPCA on bloque V* mas grande (mismo patron de missing)...")
big_block_cols = block_sizes[0][1]  # 54 columnas que comparten missing pattern
print(f"  bloque: {len(big_block_cols)} cols")
mask = df[big_block_cols[0]].notna()  # filas donde el bloque esta presente
sub = df.loc[mask, big_block_cols].astype(np.float32).sample(
    n=min(100_000, mask.sum()), random_state=42)
print(f"  filas usables: {len(sub)}")
sub = sub.dropna()  # drop residual NaN (firma calculada sobre subset)
print(f"  filas tras dropna: {len(sub)}")
Xs = sub.values
Xs = np.sign(Xs) * np.log1p(np.abs(Xs))  # estabiliza escalas heterogeneas
Xs = StandardScaler().fit_transform(Xs)

n_pcs = min(len(big_block_cols), 50)
pca = PCA(n_components=n_pcs, random_state=42)
pca.fit(Xs)
cum = np.cumsum(pca.explained_variance_ratio_) * 100

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(range(1, n_pcs + 1), cum, marker="o", color="#E94F37", linewidth=2, markersize=4)
ax.axhline(90, color="gray", linestyle="--", linewidth=0.8, label="90%")
ax.axhline(95, color="gray", linestyle=":",  linewidth=0.8, label="95%")
n90 = int(np.argmax(cum >= 90)) + 1 if (cum >= 90).any() else n_pcs
n95 = int(np.argmax(cum >= 95)) + 1 if (cum >= 95).any() else n_pcs
ax.axvline(n90, color="#5DA9E9", linestyle="--", linewidth=0.8)
ax.set_xlabel("Número de componentes principales")
ax.set_ylabel("% varianza acumulada")
ax.set_title(f"PCA sobre bloque V* mas grande ({len(big_block_cols)} cols) — "
             f"{n90} PCs el 90% · {n95} PCs el 95%",
             fontweight="bold", fontsize=11)
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, 105)
plt.tight_layout()
plt.savefig(PLOTS / "10_v_pca.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 11: Mutual information vs isFraud ───────────────────────────────────
print("\nMutual information V* vs isFraud (sample 100k)...")
y_s = sample["isFraud"].values
Xs_mi = SimpleImputer(strategy="median").fit_transform(sample[V_COLS].astype(np.float32))
mi = mutual_info_classif(Xs_mi, y_s, random_state=42, n_neighbors=3)
mi_s = pd.Series(mi, index=V_COLS).sort_values(ascending=False)
top20 = mi_s.head(20)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.barh(top20.index[::-1], top20.values[::-1], color="#E94F37")
ax.set_xlabel("Mutual information con isFraud")
ax.set_title("Top 20 variables V* por MI (informativas pese a anonimizadas)",
             fontweight="bold", fontsize=11)
plt.tight_layout()
plt.savefig(PLOTS / "11_v_mutual_info.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 12: Fraud rate por deciles top 3 V* ─────────────────────────────────
print("\nFraud rate por deciles de top 3 V*...")
top3 = mi_s.head(3).index.tolist()
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, col in zip(axes, top3):
    s = sample[[col, "isFraud"]].dropna()
    if len(s) < 100:
        ax.set_visible(False); continue
    s["dec"] = pd.qcut(s[col], q=10, duplicates="drop", labels=False)
    g = s.groupby("dec")["isFraud"].mean() * 100
    ax.bar(g.index.astype(int), g.values, color="#E94F37", edgecolor="white")
    ax.axhline(y_s.mean()*100, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(f"{col} (MI={mi_s[col]:.4f})", fontweight="bold", fontsize=10)
    ax.set_xlabel("Decil")
axes[0].set_ylabel("% fraude")
plt.suptitle("Fraude por decil — top 3 V* por MI", fontweight="bold", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(PLOTS / "12_v_fraud_by_decile.png", dpi=160, bbox_inches="tight")
plt.close()

# ── Stats ────────────────────────────────────────────────────────────────────
stats_anon = {
    "n_v_cols": len(V_COLS),
    "n_id_num_cols": len(ID_NUM),
    "n_missing_blocks_v": len(block_sizes),
    "biggest_block_size": block_sizes[0][0],
    "pca_n90": int(n90),
    "pca_n95": int(n95),
    "mi_top5": mi_s.head(5).round(5).to_dict(),
    "mi_max": float(mi_s.max()),
    "mi_median": float(mi_s.median()),
}
(OUT / "stats_anon.json").write_text(json.dumps(stats_anon, indent=2))
print("\nStats anon:", json.dumps(stats_anon, indent=2))
print(f"\nPlots saved at {PLOTS}")
