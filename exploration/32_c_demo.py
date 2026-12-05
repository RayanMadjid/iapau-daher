"""C7 — Données de la démo animée de l'oral : une batterie de test prédite au fil de sa vie.

Batterie choisie représentative, pas flatteuse : son erreur médiane sur la date du passage à 80 %
(56 EFC pour le LightGBM, 210 pour la pente, d'après figures/rul_par_origine.csv) est proche de la médiane
de toutes les batteries (52 et 190). Le modèle est entraîné sur les 4 autres plis : la batterie n'est jamais vue.
Pour 9 origines réparties de sa naissance au passage sous 80 %, on prédit le SoH sur une grille d'EFC futurs
(tous les 20 EFC, jusqu'à 1600 EFC après l'origine) avec le LightGBM (recette 04_lgbm.py) et la pente (pente.py),
et on lit le premier passage sous 80 %. Même méthode que 30_c_rul.py.
Nécessite la garde `if __name__ == "__main__":` dans 04_lgbm.py.
Sortie : figures/demo_batterie.json (vraie courbe soh_pct, points de CU, prévisions par origine).
Le deck de l'oral (slide « Une batterie jamais vue, prédite au fil de sa vie ») est construit à partir de ce fichier.

Résultats (samedi 5 décembre, cell_0e8dfbdc073358fd, domaine 4f3c, passage réel sous 80 % à 868 EFC ;
passage prévu, en EFC) :
  origine     2    113    218    322    434    546    650    755    867
  LightGBM  162    793    798    882    774    806    850    915    887
  pente       —    593    818   1102   1094   1086   1050   1015    887
Avec un seul CU, le LightGBM se trompe beaucoup (706 EFC trop tôt) ; ensuite il reste à 14–94 EFC de la vraie date,
alors que la pente l'annonce jusqu'à 234 EFC trop tard (et 275 trop tôt au début).
La dernière origine, presque sur le passage, n'est pas montrée dans la démo.
"""
import importlib
import json
import sys

import numpy as np
import pente
from validation import ROOT, FEATURES, load_train, make_folds

lgbm = importlib.import_module("04_lgbm")
OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
CELL = sys.argv[1] if len(sys.argv) > 1 else "cell_0e8dfbdc073358fd"
SEUIL, PAS, PORTEE, N_ORIGINES = 80.0, 20.0, 1600.0, 9


def premier_passage(grid, pred):
    sous = np.flatnonzero(np.asarray(pred) < SEUIL)
    return float(grid[sous[0]]) if sous.size else None


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    k = folds[CELL]
    train = df[~df["cell_id"].isin(folds.index[folds == k])]
    m_lgbm, m_pente = lgbm.fit_lgbm(train), pente.fit(train)

    g = df[df["cell_id"] == CELL].sort_values("point_index").reset_index(drop=True)
    efc, soh = g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float)
    efc80 = efc[np.flatnonzero(soh < SEUIL)[0]]
    hist = g[FEATURES]
    cu = g.drop_duplicates(["EFC_last_cu", "soh_last_cu"])[["EFC_last_cu", "soh_last_cu"]].to_numpy(float)

    # origines du protocole serveur (une ligne sur 8), tant que le dernier CU est au-dessus de 80 %
    origines = [o for o in range(0, len(g), 8) if efc[o] < efc80 and g["soh_last_cu"].iloc[o] >= SEUIL]
    choix = np.unique(np.linspace(0, len(origines) - 1, N_ORIGINES).round().astype(int))
    etapes = []
    for i in choix:
        o = origines[i]
        h = hist.iloc[: o + 1]
        grid = efc[o] + np.arange(PAS, PORTEE + PAS, PAS)
        p_l = np.asarray(lgbm.predict_lgbm(m_lgbm, h, grid), float)
        p_p = np.asarray(pente.predict(m_pente, h, grid), float)
        etapes.append({"o": round(efc[o], 1), "cu": round(float(h["EFC_last_cu"].iloc[-1]), 1),
                       "l": [round(v, 2) for v in p_l], "p": [round(v, 2) for v in p_p],
                       "cl": premier_passage(grid, p_l), "cp": premier_passage(grid, p_p)})
        print(f"origine {efc[o]:6.0f} EFC : passage prévu LightGBM {etapes[-1]['cl']}, pente {etapes[-1]['cp']} "
              f"(réel {efc80:.0f})", flush=True)

    pas_courbe = max(1, len(g) // 120)
    out = {"cell": CELL, "dom": g["domain_id"].iloc[0][-4:], "efc80": round(efc80, 1),
           "true": [[round(a, 1), round(b, 2)] for a, b in zip(efc[::pas_courbe], soh[::pas_courbe])],
           "cu": [[round(a, 1), round(b, 2)] for a, b in cu], "frames": etapes}
    (OUT / "demo_batterie.json").write_text(json.dumps(out))
    print(f"écrit : {OUT / 'demo_batterie.json'}")
