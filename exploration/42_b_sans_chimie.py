"""B13a — Le modèle de main SANS les 4 features chimie (= B3 seul : origines /8, features de base).

Sert à savoir, en domaine exclu, si c'est B6 ou B3 qui dégrade 4f3c jamais vu (question ouverte de B10).
"""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
origin_features_base = lgbm.origin_features
CHIMIE = ["soc_haut_est", "soc_bas_est", "stress_sei", "stress_plating"]


def origin_features_sans_chimie(history):
    f = origin_features_base(history)
    for k in CHIMIE:
        f.pop(k, None)
    return f


lgbm.origin_features = origin_features_sans_chimie

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B13a. sans chimie (B3 seul)", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
