"""Vérifie les 3 hypothèses du contrôle qualité."""
from validation import load_train

df = load_train()
g = df.groupby("cell_id")

d = g["EFC"].diff()
print("EFC qui recule :", int((d < 0).sum()), "| EFC qui stagne :", int((d == 0).sum()))
stag = df[d == 0]
print(f"Lignes qui stagnent : fraction de repos médiane {stag['rest_fraction'].median():.2f}"
      f" | durée médiane {stag['duration_hours'].median():.1f} h")

avance = (df["EFC_last_cu"] - df["EFC"])[lambda s: s > 1e-6]
print("\nAvance du CU sur la fin du résumé (en EFC) :")
print(avance.describe().round(2).to_string())

last = g[["age_days", "EFC"]].last()
jours_par_efc = last["age_days"] / last["EFC"]
print(f"\nBatteries à plus d'1 jour par EFC (surtout calendaires) : {int((jours_par_efc > 1).sum())} sur {len(last)}")