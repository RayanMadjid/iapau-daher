"""C2 — Transfert : entraîner sur 2 domaines, tester sur le 3e, jamais vu.

C'est la situation d'une nouvelle cellule chez Daher. On compare au score « domaine connu » (5 plis).
Nécessite la garde `if __name__ == "__main__":` dans 04_lgbm.py, sinon l'import relance sa validation.

Résultats (samedi 5 décembre, MAE par domaine, en points) :
  domaine testé            4f3c   8ee9   ddb3   macro (131 batteries)
  LightGBM, domaine connu  2,86   3,83   3,92   2,984
  LightGBM, jamais vu      5,57   4,85   4,22   5,431
  pente, jamais vu         5,96   4,44   4,61   5,788   (25_c_pente_validation.py)
  GRU fourni, jamais vu    6,00   5,25   5,55   5,931   (27_c_gru_pente_melange.py)
  persistance              11,19  9,47   10,63  11,07   (n'apprend rien : identique)
Lecture : 4f3c « jamais vu » n'est appris que sur 16 batteries ; avec ~11 batteries des 3 domaines,
le LightGBM fait déjà 5,20 sur 4f3c (23_c_efficacite_donnees.py). La chute vient donc surtout du
manque de données. Le vrai coût d'un domaine inconnu se lit sur 8ee9 (+1,0) et ddb3 (+0,3).
"""
import importlib

import numpy as np
from validation import load_train, score, report

lgbm = importlib.import_module("04_lgbm")


def persistance(model, history, target_efc):
    return np.full(len(target_efc), history["soh_last_cu"].iloc[-1])


if __name__ == "__main__":
    df = load_train()
    results = []
    for dom in sorted(df["domain_id"].unique()):
        test = df[df["domain_id"] == dom]
        model = lgbm.fit_lgbm(df[df["domain_id"] != dom])
        res = score(model, lgbm.predict_lgbm, test)
        results.append(res)
        report(f"{dom[-4:]} jamais vu, LightGBM", res)
        report(f"{dom[-4:]} jamais vu, persistance", score(None, persistance, test))
    import pandas as pd
    report("LightGBM, domaine exclu", pd.concat(results, ignore_index=True))
