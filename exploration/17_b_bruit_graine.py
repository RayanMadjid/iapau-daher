"""B9 — Quelle est l'ampleur du hasard ? Même modèle, seule la graine aléatoire change.

subsample et colsample_bytree tirent au hasard lignes et colonnes pour chaque arbre :
changer la graine donne un autre modèle, aussi bon en principe. L'écart entre graines
est le « bruit » : un gain plus petit que lui n'est pas une preuve.

Usage : python 17_b_bruit_graine.py <graine> [expérience à re-tester, ex. 12_b_chimie]
"""
import importlib
import sys

from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")

if __name__ == "__main__":
    graine = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    nom = "référence"
    if len(sys.argv) > 2:  # l'import de l'expérience applique sa modification à lgbm
        importlib.import_module(sys.argv[2])
        nom = sys.argv[2]
    lgbm.PARAMS = {**lgbm.PARAMS, "random_state": graine}
    df = load_train()
    folds = make_folds(df)
    report(f"B9. {nom} graine {graine}", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
