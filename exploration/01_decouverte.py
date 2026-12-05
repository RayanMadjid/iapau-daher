from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # remonte au dossier for_students
df = pd.read_parquet(ROOT / "train.parquet")

print("=== 1. Taille du tableau ===")
print(df.shape)

print("\n=== 2. Colonnes et types ===")
print(df.dtypes.to_string())

print("\n=== 3. Cellules et domaines ===")
print("Nombre de cellules :", df["cell_id"].nunique())
print(df.groupby("domain_id")["cell_id"].nunique().rename("nb_cellules").to_string())

print("\n=== 4. Nombre de lignes par cellule ===")
print(df.groupby("cell_id").size().describe().round(1).to_string())

print("\n=== 5. Valeurs manquantes par colonne ===")
manquants = df.isna().sum()
print(manquants[manquants > 0].to_string() if manquants.any() else "Aucune")

print("\n=== 6. Aperçu des 5 premières lignes d'une cellule ===")
premiere = df["cell_id"].iloc[0]
print(df[df["cell_id"] == premiere].sort_values("point_index").head().T.to_string())