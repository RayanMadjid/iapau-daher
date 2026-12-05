"""B14 — Combinaison B11 (résistance relative) + B12 (charge au froid), par-dessus le modèle de main.

Seuls, chacun donne 2,813 (−0,025 par rapport à 2,838) : dans la zone du bruit. S'additionnent-ils ?
"""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
importlib.import_module("40_b_resistance")   # ajoute r_hausse, r_tendance
importlib.import_module("41_b_charge_froid")  # puis charge_froid_recent, charge_froid_cumul

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B14. résistance + froid", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
