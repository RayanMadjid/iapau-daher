"""B3 — Hypothèse : une origine toutes les 8 lignes (au lieu de 16) donne plus d'exemples variés."""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
lgbm.ORIGIN_STRIDE = 8  # comme le serveur

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B3. origines /8", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
