"""Entraîne le modèle de la démo : même LightGBM que la soumission n°2, mais SANS les batteries du pli 4.

Pourquoi le pli 4 : la batterie de la démo de Louis (C7, cell_0e8dfbdc073358fd, choisie typique) y est.
Toutes les batteries du pli 4 sont donc jamais vues par ce modèle : la démo est honnête.
Le modèle de la vraie soumission (mes_soumissions/lgbm/model.txt) n'est pas touché.

Lancer depuis la racine du dépôt : python demo/entrainer_demo.py   (1 à 2 minutes)
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exploration"))
from validation import load_train, make_folds  # noqa: E402

lgbm = importlib.import_module("04_lgbm")  # nom qui commence par un chiffre : import via importlib
PLI_DEMO = 4

df = load_train()
folds = make_folds(df)
train = df[~df["cell_id"].isin(folds.index[folds == PLI_DEMO])]
print(f"Entraînement sans le pli {PLI_DEMO} : {train['cell_id'].nunique()} batteries")
model = lgbm.fit_lgbm(train)
out = Path(__file__).resolve().parent / "model_sans_pli4.txt"
model.booster_.save_model(str(out))
print(f"Modèle enregistré : {out}")
