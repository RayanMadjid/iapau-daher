"""B5 — Hypothèse : décrire l'usage sur 64 cycles (au lieu de 32) le rend moins bruité."""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
import features  # le même module que celui chargé par 04_lgbm

features.WINDOW = 64

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B5. fenêtre usage 64", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
