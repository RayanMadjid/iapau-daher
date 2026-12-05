"""B2 — Hypothèse : imposer que la baisse augmente avec l'horizon réduit les erreurs.

Constat : LightGBM refuse `monotone_constraints` avec l'objectif L1 (« Cannot use monotone_constraints
in regression_l1 objective »). On garde donc L1 (= la MAE du score) et on impose la monotonie
APRÈS la prédiction : en parcourant les cibles de la plus proche à la plus lointaine, la baisse
prédite ne peut que croître (maximum cumulé).
"""
import importlib

import numpy as np
from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")


def predict_b2(model, history, target_efc):
    orig = lgbm.origin_features(history)
    target_efc = np.asarray(target_efc, float)
    X = lgbm.pair_features(orig, target_efc)[model.feature_name_]
    drop = np.maximum(model.predict(X), 0.0)
    order = np.argsort(target_efc, kind="stable")  # de la cible la plus proche à la plus lointaine
    drop[order] = np.maximum.accumulate(drop[order])  # la baisse ne diminue jamais avec l'horizon
    return orig["soh_cu"] - drop


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B2. monotonie (post)", cross_validate(lgbm.fit_lgbm, predict_b2, df, folds))
