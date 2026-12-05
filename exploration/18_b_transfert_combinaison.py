"""B10 — La combinaison B6 + B3 tient-elle sur un domaine jamais vu ?

Même protocole que C2 (21_c_transfert.py) : entraîner sur 2 domaines, tester sur le 3e.
Référence C2 (LightGBM de base) : 4f3c 5,57 | 8ee9 4,85 | ddb3 4,22 | macro 5,431.
"""
import importlib

import pandas as pd
from validation import load_train, score, report

lgbm = importlib.import_module("04_lgbm")
importlib.import_module("11_b_combinaison")  # applique B6 (chimie) + B3 (origines /8)

if __name__ == "__main__":
    df = load_train()
    results = []
    for dom in sorted(df["domain_id"].unique()):
        test = df[df["domain_id"] == dom]
        model = lgbm.fit_lgbm(df[df["domain_id"] != dom])
        res = score(model, lgbm.predict_lgbm, test)
        results.append(res)
        report(f"{dom[-4:]} jamais vu, B6 + B3", res)
    report("B6 + B3, domaine exclu", pd.concat(results, ignore_index=True))
