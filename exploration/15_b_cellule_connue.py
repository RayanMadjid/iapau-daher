"""B7 — Exploration : connaître la cellule (proxy de la chimie) aiderait-il le modèle ?
Ne peut PAS aller dans la soumission : le serveur ne transmet pas domain_id."""
import importlib

import validation
from validation import load_train, make_folds, cross_validate, report

validation.FEATURES = validation.FEATURES + ["domain_id"]  # le test local transmet domain_id à predict
lgbm = importlib.import_module("04_lgbm")
lgbm.FEATURES = validation.FEATURES                         # et la construction des exemples aussi

df = load_train()
CODES = {d: i for i, d in enumerate(sorted(df["domain_id"].unique()))}
origin_features_base = lgbm.origin_features


def origin_features_b7(history):
    f = origin_features_base(history)
    f["domaine"] = CODES[history["domain_id"].iloc[-1]]
    return f


lgbm.origin_features = origin_features_b7

if __name__ == "__main__":
    folds = make_folds(df)
    report("B7. + cellule connue", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
