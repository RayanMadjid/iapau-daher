"""Entraîne LightGBM et l'enregistre dans mes_soumissions/lgbm/model.txt.
Option --sans-pli-0 : exclut les batteries du faux serveur, pour un test honnête."""
import importlib
import sys

from validation import ROOT, load_train, make_folds

lgbm = importlib.import_module("04_lgbm")  # nom qui commence par un chiffre : import via importlib

df = load_train()
if "--sans-pli-0" in sys.argv:
    folds = make_folds(df)
    df = df[~df["cell_id"].isin(folds.index[folds == 0])]
    print("Batteries du pli 0 exclues : modèle réservé au test sur le faux serveur")
else:
    print("Toutes les batteries utilisées : modèle pour la VRAIE soumission")

model = lgbm.fit_lgbm(df)
path = ROOT / "mes_soumissions" / "lgbm" / "model.txt"
model.booster_.save_model(str(path))
print(f"Modèle enregistré : {path}")