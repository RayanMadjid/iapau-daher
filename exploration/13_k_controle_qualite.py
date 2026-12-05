"""Contrôle qualité : repérer les incohérences avant de décider s'il faut nettoyer."""
import numpy as np
from validation import load_train, FEATURES

df = load_train()
g = df.groupby("cell_id")
num = df[FEATURES].select_dtypes("number")
cu = df.drop_duplicates(["cell_id", "EFC_last_cu"])

checks = {
    "Valeurs infinies": int(np.isinf(num.to_numpy()).sum()),
    "EFC qui recule ou stagne": int((g["EFC"].diff() <= 0).sum()),
    "Trous dans point_index": int((g["point_index"].diff() > 1).sum()),
    "delta_EFC < 0,5 (intervalle partiel)": int((df["delta_EFC"] < 0.5).sum()),
    "SoH cible qui remonte": int((g["soh_pct"].diff() > 1e-6).sum()),
    "CU plus haut que le précédent": int((cu.groupby("cell_id")["soh_last_cu"].diff() > 0).sum()),
    "EFC_last_cu > EFC de la ligne": int((df["EFC_last_cu"] > df["EFC"] + 1e-6).sum()),
    "soc_mean hors [0, 1]": int(((df["soc_mean"] < 0) | (df["soc_mean"] > 1)).sum()),
    "rest_fraction hors [0, 1]": int(((df["rest_fraction"] < 0) | (df["rest_fraction"] > 1)).sum()),
    "Température < -30 °C ou > 80 °C": int(((df["t_min"] < -30) | (df["t_max"] > 80)).sum()),
    "duration_hours > 48 h": int((df["duration_hours"] > 48).sum()),
}

print(f"=== Lignes concernées (sur {len(df)}) ===")
for name, n in checks.items():
    print(f"{name:40s} {n}")

print("\n=== Ampleur des remontées du SoH cible (points) ===")
print(g["soh_pct"].diff()[lambda s: s > 1e-6].describe().round(3).to_string())
print("\n=== Ampleur des remontées entre deux CU (points) ===")
print(cu.groupby("cell_id")["soh_last_cu"].diff()[lambda s: s > 0].describe().round(3).to_string())
print("\n=== Min / médiane / max des colonnes numériques ===")
print(num.describe(percentiles=[0.5]).T[["min", "50%", "max"]].round(2).to_string())