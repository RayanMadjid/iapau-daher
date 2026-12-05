"""Domaine exclu (protocole C2) pour n'importe quelle variante du modèle de main.

Usage : python 44_b_domaine_exclu.py [module d'expérience, ex. 40_b_resistance]
Sans argument : le modèle de main tel quel. Entraîne sur 2 domaines, teste sur le 3e, jamais vu.
"""
import importlib
import sys

import pandas as pd
from validation import load_train, score, report

lgbm = importlib.import_module("04_lgbm")

if __name__ == "__main__":
    nom = "main"
    if len(sys.argv) > 1:  # l'import de l'expérience applique sa modification à lgbm
        importlib.import_module(sys.argv[1])
        nom = sys.argv[1]
    df = load_train()
    results = []
    for dom in sorted(df["domain_id"].unique()):
        test = df[df["domain_id"] == dom]
        model = lgbm.fit_lgbm(df[df["domain_id"] != dom])
        res = score(model, lgbm.predict_lgbm, test)
        results.append(res)
        report(f"{dom[-4:]} jamais vu, {nom}", res)
    report(f"{nom}, domaine exclu", pd.concat(results, ignore_index=True))
