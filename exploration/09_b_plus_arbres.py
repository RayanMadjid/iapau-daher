"""B4 — Hypothèse : 2 fois plus d'arbres avec un pas 2 fois plus petit apprend plus finement."""
import importlib

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
lgbm.N_TREES = 800
lgbm.PARAMS = {**lgbm.PARAMS, "learning_rate": 0.025}

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B4. 800 arbres lr 0.025", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
