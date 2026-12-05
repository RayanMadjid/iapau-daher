"""B13b — Le modèle de main avec une origine toutes les 16 lignes (= B6 seul : chimie, origines /16)."""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
lgbm.ORIGIN_STRIDE = 16

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B13b. origines /16 (B6 seul)", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
