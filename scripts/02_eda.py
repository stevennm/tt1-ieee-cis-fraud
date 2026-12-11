"""EDA — IEEE-CIS Fraud Detection.
Generates plots for Entrega 2.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

DATA  = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\data")
PLOTS = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\plots")
OUT   = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\output")
PLOTS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# Style
sns.set_theme(style="whitegrid", context="paper")
PALETTE = {"legit": "#2E86AB", "fraud": "#E94F37"}

# ── Columns kept (transaction) ───────────────────────────────────────────────
TX_KEEP = [
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
    "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
] + [f"C{i}" for i in range(1, 15)] + [f"M{i}" for i in range(1, 10)]

ID_KEEP = [
    "TransactionID",
    "DeviceType", "DeviceInfo",
    "id_15", "id_28", "id_29", "id_30", "id_31",
    "id_35", "id_36", "id_37", "id_38",
]

print("Loading transaction subset…")
tx = pd.read_csv(DATA / "train_transaction.csv", usecols=TX_KEEP)
print(f"  shape: {tx.shape}")

print("Loading identity subset…")
ide = pd.read_csv(DATA / "train_identity.csv", usecols=ID_KEEP)
print(f"  shape: {ide.shape}")

print("Merging (left join)…")
df = tx.merge(ide, on="TransactionID", how="left")
print(f"  merged: {df.shape}")

# ── Stats ────────────────────────────────────────────────────────────────────
n = len(df)
n_fraud = int(df["isFraud"].sum())
fraud_rate = n_fraud / n
n_with_id = df["DeviceType"].notna().sum()

stats = {
    "n_total": n,
    "n_fraud": n_fraud,
    "n_legit": n - n_fraud,
    "fraud_rate": float(fraud_rate),
    "n_tx_columns_original": 394,
    "n_id_columns_original": 41,
    "n_columns_kept": len(TX_KEEP) + len(ID_KEEP) - 1,
    "n_with_identity": int(n_with_id),
    "identity_coverage": float(n_with_id / n),
    "amt_stats_legit": df.loc[df.isFraud == 0, "TransactionAmt"].describe().to_dict(),
    "amt_stats_fraud": df.loc[df.isFraud == 1, "TransactionAmt"].describe().to_dict(),
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=2))

# ── PLOT 1: Class balance ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 3.2))
counts = df["isFraud"].value_counts().sort_index()
labels = ["Legítima (0)", "Fraude (1)"]
colors = [PALETTE["legit"], PALETTE["fraud"]]
bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=1.5)
for bar, c in zip(bars, counts.values):
    pct = c / n * 100
    ax.text(bar.get_x() + bar.get_width() / 2, c, f"{c:,}\n({pct:.2f}%)",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Número de transacciones")
ax.set_title("Distribución de clases — desbalance severo", fontweight="bold", fontsize=11)
ax.set_ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig(PLOTS / "01_class_balance.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 2: Missingness — top 30 columns ─────────────────────────────────────
miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0].head(30)
fig, ax = plt.subplots(figsize=(7, 5))
colors_miss = ["#E94F37" if v > 0.5 else "#F2A65A" if v > 0.2 else "#5DA9E9" for v in miss.values]
ax.barh(range(len(miss)), miss.values * 100, color=colors_miss)
ax.set_yticks(range(len(miss)))
ax.set_yticklabels(miss.index, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("% de valores faltantes")
ax.set_title("Top 30 columnas con más datos faltantes", fontweight="bold", fontsize=11)
ax.axvline(50, color="gray", linestyle="--", linewidth=0.7)
plt.tight_layout()
plt.savefig(PLOTS / "02_missing_top30.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 3: TransactionAmt distribution by class (log) ───────────────────────
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for label, val, color in [("Legítima", 0, PALETTE["legit"]), ("Fraude", 1, PALETTE["fraud"])]:
    amts = df.loc[df.isFraud == val, "TransactionAmt"]
    ax.hist(np.log1p(amts), bins=70, alpha=0.6, label=label, color=color, density=True)
ax.set_xlabel("log(1 + TransactionAmt)")
ax.set_ylabel("Densidad")
ax.set_title("Distribución del monto por clase (escala log)", fontweight="bold", fontsize=11)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(PLOTS / "03_amount_dist.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 4: Fraud rate by ProductCD ──────────────────────────────────────────
prod = df.groupby("ProductCD").agg(n=("isFraud", "size"), fraud=("isFraud", "sum"))
prod["rate"] = prod["fraud"] / prod["n"] * 100
prod = prod.sort_values("rate", ascending=False)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
bars = ax.bar(prod.index, prod["rate"], color="#E94F37", edgecolor="white")
ax.axhline(fraud_rate * 100, color="gray", linestyle="--", linewidth=1, label=f"Tasa global ({fraud_rate*100:.2f}%)")
for bar, val, n_ in zip(bars, prod["rate"], prod["n"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}%\nn={n_:,}",
            ha="center", va="bottom", fontsize=8)
ax.set_ylabel("% de fraude")
ax.set_xlabel("ProductCD")
ax.set_title("Tasa de fraude por categoría de producto", fontweight="bold", fontsize=11)
ax.set_ylim(0, prod["rate"].max() * 1.30)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(PLOTS / "04_fraud_by_product.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 5: Fraud rate by card type (card4 = brand, card6 = type) ────────────
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))

for ax, col, title in zip(axes, ["card4", "card6"], ["Marca de tarjeta (card4)", "Tipo de tarjeta (card6)"]):
    g = df.groupby(col).agg(n=("isFraud", "size"), fraud=("isFraud", "sum"))
    g["rate"] = g["fraud"] / g["n"] * 100
    g = g.sort_values("rate", ascending=False)
    ax.bar(g.index.astype(str), g["rate"], color="#E94F37", edgecolor="white")
    ax.axhline(fraud_rate * 100, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("% fraude")
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(PLOTS / "05_fraud_by_card.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 6: Identity coverage by class ───────────────────────────────────────
df["has_identity"] = df["DeviceType"].notna()
cov = df.groupby("isFraud")["has_identity"].mean() * 100
fig, ax = plt.subplots(figsize=(4.8, 3))
bars = ax.bar(["Legítima", "Fraude"], cov.values, color=[PALETTE["legit"], PALETTE["fraud"]],
              edgecolor="white", linewidth=1.5)
for bar, v in zip(bars, cov.values):
    ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("% transacciones con identidad")
ax.set_title("Cobertura de tabla identity por clase", fontweight="bold", fontsize=10)
ax.set_ylim(0, max(cov.values) * 1.20)
plt.tight_layout()
plt.savefig(PLOTS / "06_identity_coverage.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 7: top P_emaildomain fraud rate ─────────────────────────────────────
em = df.groupby("P_emaildomain").agg(n=("isFraud", "size"), fraud=("isFraud", "sum"))
em = em[em["n"] >= 1000]
em["rate"] = em["fraud"] / em["n"] * 100
em = em.sort_values("rate", ascending=False).head(15)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh(em.index, em["rate"], color="#E94F37")
ax.axvline(fraud_rate * 100, color="gray", linestyle="--", linewidth=1, label=f"Tasa global ({fraud_rate*100:.2f}%)")
ax.invert_yaxis()
ax.set_xlabel("% fraude")
ax.set_title("Top 15 dominios de email del comprador por tasa de fraude\n(n ≥ 1.000)",
             fontweight="bold", fontsize=10)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(PLOTS / "07_email_fraud.png", dpi=160, bbox_inches="tight")
plt.close()

# ── PLOT 8: Temporal — fraud rate por hora del día ───────────────────────────
df["hour"] = (df["TransactionDT"] / 3600) % 24
df["hour"] = df["hour"].astype(int)
hr = df.groupby("hour").agg(n=("isFraud", "size"), fraud=("isFraud", "sum"))
hr["rate"] = hr["fraud"] / hr["n"] * 100

fig, ax1 = plt.subplots(figsize=(6.5, 3.4))
ax2 = ax1.twinx()
ax1.bar(hr.index, hr["n"], color="#5DA9E9", alpha=0.5, label="Volumen")
ax2.plot(hr.index, hr["rate"], color="#E94F37", marker="o", linewidth=2, label="% fraude")
ax2.axhline(fraud_rate * 100, color="gray", linestyle="--", linewidth=0.8)
ax1.set_xlabel("Hora del día (proxy desde TransactionDT)")
ax1.set_ylabel("Volumen de transacciones", color="#2E86AB")
ax2.set_ylabel("% fraude", color="#E94F37")
ax1.set_title("Volumen y tasa de fraude por hora", fontweight="bold", fontsize=10)
plt.tight_layout()
plt.savefig(PLOTS / "08_hourly.png", dpi=160, bbox_inches="tight")
plt.close()

print("\n✓ Plots saved at", PLOTS)
print(f"✓ Stats   saved at {OUT/'stats.json'}")
