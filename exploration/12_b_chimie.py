"""B6 — Hypothèse : des features construites à partir des mécanismes NMC/SiO améliorent la prévision.

Un arbre ne sait pas multiplier deux features : une combinaison dangereuse (chaud ET chargé,
froid ET courant) doit lui être donnée toute faite. Le facteur d'Arrhenius traduit l'accélération
des réactions avec la température ; 50 kJ/mol est un ordre de grandeur typique pour la SEI,
pas une valeur mesurée sur nos cellules.
"""
import importlib

import numpy as np
from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
origin_features_base = lgbm.origin_features

EA_SUR_R = 50000 / 8.314  # énergie d'activation typique de la SEI (~50 kJ/mol) divisée par R
T_REF = 298.15            # 25 °C, en kelvins


def origin_features_chimie(history):
    f = origin_features_base(history)
    soc, dsoc = f["soc_mean_recent"], f["soc_std_recent"]
    f["soc_haut_est"] = soc + 2 * dsoc  # haut de la fenêtre : cathode NMC + SEI
    f["soc_bas_est"] = soc - 2 * dsoc   # bas de la fenêtre : silicium de l'anode
    arrhenius = np.exp(-EA_SUR_R * (1 / (f["t_mean_recent"] + 273.15) - 1 / T_REF))
    f["stress_sei"] = arrhenius * max(f["soc_haut_est"], 0.0)                       # chaud ET chargé
    f["stress_plating"] = f["cold_hours_cumulative_per_efc"] * f["i_rms_recent"]  # froid ET courant
    return f


lgbm.origin_features = origin_features_chimie

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B6. + features chimie", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
