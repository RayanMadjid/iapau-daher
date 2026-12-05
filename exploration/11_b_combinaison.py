"""Combinaison — Les idées gardées s'additionnent-elles ? B6 (chimie) + B3 (origines toutes les 8 lignes).

Déjà testé : B6 + B1 = 2,937, moins bien que B6 seul (2,911) → B1 écarté.

Deux idées gardées séparément ne s'additionnent pas toujours : on les mesure ensemble.
"""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
importlib.import_module("12_b_chimie")         # remplace lgbm.origin_features par la version chimie
lgbm.ORIGIN_STRIDE = 8                              # B3 : une origine toutes les 8 lignes

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B6 + B3", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
