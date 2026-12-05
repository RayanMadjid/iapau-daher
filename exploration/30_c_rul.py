"""C5 — Durée de vie restante (RUL) : quand la batterie passera-t-elle sous 80 % de SoH ?

Sur les 5 plis communs. Pour chaque batterie de test qui passe sous 80 %, et chaque origine (une ligne sur 8)
où le dernier CU connu est encore au-dessus de 80 %, on prédit le SoH sur une grille d'EFC futurs
et on lit le premier passage sous 80 %. Erreur = EFC prédit − EFC réel du passage (négatif = alerte en avance).
Si le modèle ne prévoit aucun passage dans la grille, la prédiction vaut la fin de grille (cas compté à part).
LightGBM (recette 04_lgbm.py) comparé à la pente (pente.py).
Nécessite la garde `if __name__ == "__main__":` dans 04_lgbm.py.
Sorties : figures/rul_erreur.png, figures/rul_par_origine.csv.

Résultats (samedi 5 décembre, 126 batteries, 10 340 origines ; médiane des batteries, en EFC) :
  vie restante réelle      < 100   100–200  200–400  400–800  > 800
  erreur LightGBM            25      51       80      125      253
  erreur pente               43     114      235      363      466
  biais LightGBM (+ = tard)  +8     +15       −1      −44     −167
  biais pente                +16    +60     +111     +215     +209
  part « en retard de > 50 EFC » : LightGBM 17–32 %, pente 37–54 %
Aucun passage prévu dans la grille : LightGBM 0 %, pente 2,8 %.
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pente
from validation import ROOT, FEATURES, load_train, make_folds

lgbm = importlib.import_module("04_lgbm")
OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
SEUIL = 80.0
PAS, PORTEE = 5.0, 3000.0          # grille d'EFC futurs : tous les 5 EFC, jusqu'à 3000 EFC après l'origine
TRANCHES = [0, 100, 200, 400, 800, np.inf]
GREEN, GREY = "#2f8f2f", "#8a9a94"


def premier_passage(efc_grid, pred):
    sous = np.flatnonzero(pred < SEUIL)
    return (efc_grid[sous[0]], True) if sous.size else (efc_grid[-1], False)


def rul_batteries(models, df_test):
    rows = []
    for cell_id, g in df_test.groupby("cell_id"):
        g = g.sort_values("point_index")
        efc = g["EFC"].to_numpy(float)
        sous = np.flatnonzero(g["soh_pct"].to_numpy(float) < SEUIL)
        if not sous.size:
            continue
        efc80 = efc[sous[0]]
        hist = g[FEATURES].reset_index(drop=True)
        for o in range(0, len(g), 8):
            h = hist.iloc[: o + 1]
            if efc[o] >= efc80 or h["soh_last_cu"].iloc[-1] < SEUIL:
                break
            grid = efc[o] + np.arange(PAS, PORTEE + PAS, PAS)
            row = {"cell_id": cell_id, "domaine": g["domain_id"].iloc[0][-4:],
                   "efc_origine": efc[o], "rul_vraie": efc80 - efc[o]}
            for name, (model, predict) in models.items():
                passage, trouve = premier_passage(grid, predict(model, h, grid))
                row[f"rul_{name}"] = passage - efc[o]
                row[f"trouve_{name}"] = trouve
            rows.append(row)
    return pd.DataFrame(rows)


def resume(res, noms):
    """MAE en EFC par tranche de vie restante : moyenne par batterie, puis par tranche."""
    res = res.assign(tranche=pd.cut(res["rul_vraie"], TRANCHES))
    for n in noms:
        res[f"err_{n}"] = (res[f"rul_{n}"] - res["rul_vraie"]).abs()
        res[f"biais_{n}"] = res[f"rul_{n}"] - res["rul_vraie"]
    cols = [f"err_{n}" for n in noms] + [f"biais_{n}" for n in noms]
    per_cell = res.groupby(["tranche", "cell_id"], observed=True)[cols].mean()
    table = per_cell.groupby("tranche", observed=True).median()
    table["batteries"] = per_cell.groupby("tranche", observed=True).size()
    return table


def figure(table):
    labels = ["< 100", "100–200", "200–400", "400–800", "> 800"][: len(table)]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (col, color, label) in enumerate([("err_lgbm", GREEN, "LightGBM"), ("err_pente", GREY, "Pente (sans ML)")]):
        b = ax.bar(x + (i - 0.5) * 0.38, table[col], 0.38, color=color, label=label)
        ax.bar_label(b, labels=[f"{v:.0f}" for v in table[col]], fontsize=8, padding=2)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Vie restante réelle avant 80 % (EFC)")
    ax.set_ylabel("Erreur sur la date du passage à 80 %\n(EFC, médiane des batteries)")
    ax.set_title("Plus l'échéance est proche, plus la date prédite est précise", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "rul_erreur.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    parts = []
    for k in sorted(folds.unique()):
        test_ids = folds.index[folds == k]
        train = df[~df["cell_id"].isin(test_ids)]
        models = {"lgbm": (lgbm.fit_lgbm(train), lgbm.predict_lgbm),
                  "pente": (pente.fit(train), pente.predict)}
        parts.append(rul_batteries(models, df[df["cell_id"].isin(test_ids)]))
        print(f"pli {k} : {len(parts[-1])} origines", flush=True)
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(OUT / "rul_par_origine.csv", index=False)
    print(f"{res['cell_id'].nunique()} batteries, {len(res)} origines ; aucun passage prévu dans la grille : "
          f"LightGBM {(~res['trouve_lgbm']).mean():.1%}, pente {(~res['trouve_pente']).mean():.1%}")
    table = resume(res, ["lgbm", "pente"])
    print(table.round(0).to_string())
    figure(table)
