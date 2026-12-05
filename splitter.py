from pathlib import Path
import shutil
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026
VAL_FRACTION = 0.20

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "val_split"

OUT.mkdir(parents=True, exist_ok=True)


df = pd.read_parquet(ROOT / "train.parquet")

print("Dataset initial :", df.shape)
print("Nombre de cellules :", df["cell_id"].nunique())

rng = np.random.default_rng(SEED)


val_cells = []

for domain, group in df.groupby("domain_id"):
    cells = np.sort(group["cell_id"].unique())

    n_val = max(1, int(round(VAL_FRACTION * len(cells))))

    selected = rng.choice(
        cells,
        size=n_val,
        replace=False
    )

    val_cells.extend(selected.tolist())

# ==========================================
# 3. SÉPARATION PAR CELLULE ENTIÈRE
# ==========================================

is_val = df["cell_id"].isin(val_cells)

train_df = df.loc[~is_val].copy()
test_df = df.loc[is_val].copy()

# Tri chronologique
train_df = train_df.sort_values(
    ["cell_id", "point_index"]
)

test_df = test_df.sort_values(
    ["cell_id", "point_index"]
)

# ==========================================
# 4. SAUVEGARDE
# ==========================================

train_df.to_parquet(
    OUT / "train.parquet",
    index=False
)

test_df.to_parquet(
    OUT / "test.parquet",
    index=False
)

shutil.copy2(
    ROOT / "schema.json",
    OUT / "schema.json"
)

# ==========================================
# 5. VÉRIFICATIONS
# ==========================================

train_cells = set(train_df["cell_id"].unique())
test_cells = set(test_df["cell_id"].unique())

assert train_cells.isdisjoint(test_cells), \
    "ERREUR : une cellule apparaît dans train et test !"

assert len(train_cells | test_cells) == df["cell_id"].nunique(), \
    "ERREUR : certaines cellules sont manquantes !"

print("\n========== RÉSULTAT ==========")

print("Train :", train_df.shape)
print("Test  :", test_df.shape)

print("\nCellules train :", len(train_cells))
print("Cellules test  :", len(test_cells))

print("\nRépartition par domaine :")

print("\nTRAIN")
print(train_df.groupby("domain_id")["cell_id"].nunique())

print("\nTEST")
print(test_df.groupby("domain_id")["cell_id"].nunique())

print("\nFichiers générés dans :", OUT.resolve())
print("Validation terminée avec succès !")