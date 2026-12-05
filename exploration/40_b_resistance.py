"""B11 — Hypothèse : la hausse de la résistance interne approchée aide à prévoir la baisse de SoH.

L'organisateur confirme que la résistance monte en fin de vie, et C9 (34_c_resistance.py) montre que
R_app = v_std / i_std suit le SoH (Spearman intra-batterie −0,97). Le modèle ne l'utilise pas encore.
R_app absolue dépend de la taille de la cellule (médiane 0,19 Ω sur 4f3c, 0,07 Ω sur ddb3) : ce serait
une empreinte du domaine, mauvaise pour le transfert. On ne donne donc que des grandeurs RELATIVES :
- r_hausse : R_app récente (médiane des 32 derniers cycles) / R_app de début de vie (après le rodage) ;
- r_tendance : R_app récente / R_app des 32 cycles précédents (accélération récente).
Tout est calculé sur l'historique seul (pas de fuite) : la référence de début de vie est prise entre
20 et 120 EFC, ou sur les premiers cycles disponibles si l'historique est plus court.
"""
import importlib

import numpy as np
import pandas as pd
from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
origin_features_base = lgbm.origin_features

I_MIN = 0.1  # en dessous, le courant varie trop peu pour que le rapport ait un sens (repos)


def r_app(history):
    v = pd.to_numeric(history["v_std"], errors="coerce").to_numpy(float)
    i = pd.to_numeric(history["i_std"], errors="coerce").to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(i > I_MIN, v / i, np.nan)


def resistance_features(history):
    r = r_app(history)
    efc = pd.to_numeric(history["EFC"], errors="coerce").to_numpy(float)
    ref_zone = r[(efc >= 20) & (efc <= 120)]
    if np.sum(np.isfinite(ref_zone)) < 16:
        ref_zone = r[:64]
    ref = np.nanmedian(ref_zone) if np.any(np.isfinite(ref_zone)) else np.nan
    recent = np.nanmedian(r[-32:]) if np.any(np.isfinite(r[-32:])) else np.nan
    avant = r[-64:-32]
    precedent = np.nanmedian(avant) if np.any(np.isfinite(avant)) else np.nan
    ok = lambda a, b: a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
    return {"r_hausse": ok(recent, ref), "r_tendance": ok(recent, precedent)}


def origin_features_b11(history):
    f = origin_features_base(history)
    f.update(resistance_features(history))
    return f


lgbm.origin_features = origin_features_b11

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B11. + résistance relative", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
