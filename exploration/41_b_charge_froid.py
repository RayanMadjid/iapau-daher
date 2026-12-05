"""B12 — Hypothèse : la charge au froid, mesurée directement, prévoit mieux le dépôt de lithium.

L'organisateur : « la charge à froid a tendance à beaucoup dégrader l'état de santé ». Notre feature
stress_plating multiplie froid × i_rms, qui mélange charge et décharge. On ajoute la quantité de
charge faite au froid, pondérée par l'écart à 15 °C (0 à 15 °C et plus, 1 à 0 °C) :
- charge_froid_recent : moyenne sur les 32 derniers cycles de charge_Ah × froid ;
- charge_froid_cumul : la même chose cumulée depuis le début, par EFC.
"""
import importlib

import numpy as np
import pandas as pd
from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
origin_features_base = lgbm.origin_features

T_FROID = 15.0  # °C : au-dessus, on considère qu'il n'y a pas de risque de dépôt de lithium


def charge_froid(history):
    q = pd.to_numeric(history["charge_Ah"], errors="coerce").to_numpy(float)
    t = pd.to_numeric(history["t_mean"], errors="coerce").to_numpy(float)
    return np.nan_to_num(q * np.clip((T_FROID - t) / T_FROID, 0.0, 1.0))


def origin_features_b12(history):
    f = origin_features_base(history)
    cf = charge_froid(history)
    f["charge_froid_recent"] = float(cf[-32:].mean())
    f["charge_froid_cumul"] = float(cf.sum()) / max(f["efc_origin"], 1.0)
    return f


lgbm.origin_features = origin_features_b12

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B12. + charge au froid", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
