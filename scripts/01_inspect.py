"""Quick schema inspection of IEEE-CIS data."""
import pandas as pd
from pathlib import Path
import json

DATA = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\data")
OUT  = Path(r"E:\Steven\Facultad\MAESTRIA\TT1\output")
OUT.mkdir(exist_ok=True)

# Read just first 1000 rows to inspect schema fast
tx_sample = pd.read_csv(DATA / "train_transaction.csv", nrows=1000)
id_sample = pd.read_csv(DATA / "train_identity.csv", nrows=1000)

print("=" * 60)
print("TRANSACTION TABLE")
print("=" * 60)
print(f"Sample shape: {tx_sample.shape}")
print(f"Columns ({len(tx_sample.columns)}):")
for c in tx_sample.columns:
    print(f"  {c}: {tx_sample[c].dtype}")

print()
print("=" * 60)
print("IDENTITY TABLE")
print("=" * 60)
print(f"Sample shape: {id_sample.shape}")
print(f"Columns ({len(id_sample.columns)}):")
for c in id_sample.columns:
    print(f"  {c}: {id_sample[c].dtype}")

# Full row counts (read just one column)
n_tx = sum(1 for _ in open(DATA / "train_transaction.csv")) - 1
n_id = sum(1 for _ in open(DATA / "train_identity.csv")) - 1
print()
print(f"Full transaction rows: {n_tx:,}")
print(f"Full identity rows:    {n_id:,}")
print(f"Identity coverage:     {n_id/n_tx:.1%}")

# Save schema for later
schema = {
    "tx_cols": list(tx_sample.columns),
    "tx_dtypes": {c: str(tx_sample[c].dtype) for c in tx_sample.columns},
    "id_cols": list(id_sample.columns),
    "id_dtypes": {c: str(id_sample[c].dtype) for c in id_sample.columns},
    "n_tx": n_tx, "n_id": n_id,
}
(OUT / "schema.json").write_text(json.dumps(schema, indent=2))
print(f"\nSchema saved -> {OUT/'schema.json'}")
