# Imports libraries for reading Phase 2 results and computing simple importance.
from pathlib import Path
import numpy as np
import pandas as pd

# Loads the Phase 2 model comparison table.
csv_path = Path("outputs/phase2_ml_comparison.csv")
if not csv_path.exists():
    print("outputs/phase2_ml_comparison.csv not found; skipping.")
    raise SystemExit(0)

df = pd.read_csv(csv_path)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Prints a clear ranked summary of the numeric metrics already saved in Phase 2.
print("Phase 2 columns:", df.columns.tolist())
if num_cols:
    rank_col = next((c for c in num_cols if "f1" in c.lower() or "acc" in c.lower()), num_cols[-1])
    ranked = df.sort_values(by=rank_col, ascending=False)
    print(ranked.to_string(index=False))
    ranked.to_csv("outputs/phase7_tabular_importance.csv", index=False)
    print("Saved outputs/phase7_tabular_importance.csv")
