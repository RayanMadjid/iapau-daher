"""C8 — Chiffres « leviers d'usage » de l'oral, tirés des tableaux de C3 et C6 (aucun entraînement, quelques secondes).

1. Pour chaque condition d'usage, on range les 131 batteries en trois tiers d'exposition et on compare la vitesse de
   perte médiane (points de SoH pour 100 EFC) du tiers le moins exposé et du tiers le plus exposé.
2. Parmi les 47 batteries avec genou, on coupe à la médiane du temps passé à SoC haut et on compare l'EFC médian du genou.
Entrées : figures/conditions_par_batterie.csv (22_c_conditions.py), figures/genou_par_batterie.csv (31_c_genou.py).

Résultats (samedi 5 décembre) :
  condition (tiers bas → tiers haut)   perte /100 EFC        rapport
  heures à SoC haut par EFC            2,2 → 5,5             ×2,5
  froid par EFC                        2,8 → 8,1             ×2,9
  part de temps au repos               2,9 → 6,0             ×2,1
  température moyenne                  5,1 → 2,6             ÷2 (les plus chaudes vieillissent moins vite)
  genou : peu exposées au SoC haut vers 1150 EFC, très exposées vers 660 EFC (médianes, 24 et 23 batteries)
Ce sont des corrélations : le repos est lié au froid (Spearman 0,46), et « chaud » veut surtout dire « pas froid ».
"""
import pandas as pd
from validation import ROOT

FIG = ROOT / "exploration" / "figures"
CONDITIONS = [("soc_haut_par_efc", "heures à SoC haut par EFC"), ("froid_par_efc", "froid par EFC"),
              ("rest_fraction", "part de temps au repos"), ("t_mean", "température moyenne")]


def tiers(cells, col):
    """Vitesse de perte médiane (points pour 100 EFC) du tiers le moins et le plus exposé."""
    t = pd.qcut(cells[col].rank(method="first"), 3, labels=["bas", "moyen", "haut"])
    v = cells.groupby(t, observed=True)["perte_par_efc"].median() * 100
    return v["bas"], v["haut"]


if __name__ == "__main__":
    cells = pd.read_csv(FIG / "conditions_par_batterie.csv")
    print(f"{len(cells)} batteries")
    for col, nom in CONDITIONS:
        bas, haut = tiers(cells, col)
        print(f"  {nom:28s} {bas:4.1f} -> {haut:4.1f} points / 100 EFC   rapport {haut / bas:4.2f}")

    genou = pd.read_csv(FIG / "genou_par_batterie.csv")
    genou = genou[genou["genou"]].merge(cells[["cell_id", "soc_haut_par_efc"]], on="cell_id")
    med = genou["soc_haut_par_efc"].median()
    peu, tres = genou[genou["soc_haut_par_efc"] <= med], genou[genou["soc_haut_par_efc"] > med]
    print(f"genou ({len(genou)} batteries, coupure à {med:.2f} h à SoC haut par EFC) : "
          f"peu exposées {peu['efc_genou'].median():.0f} EFC ({len(peu)}), très exposées {tres['efc_genou'].median():.0f} EFC ({len(tres)})")
