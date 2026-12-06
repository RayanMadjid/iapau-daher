"""B15 — Hypothèse : une loi physique (racine + linéaire), calée sur les CU passés de chaque batterie,
guide le modèle aux longs horizons. Le terme en racine traduit la croissance de la SEI, qui ralentit ;
il explique l'amortissement que C a dû ajouter à la main à la pente (h / (1 + h/800))."""
import importlib

import numpy as np
from scipy.optimize import nnls  # installé avec LightGBM
from banc import evaluer

lgbm = importlib.import_module("04_lgbm")  # référence : B14 (résistance + charge au froid)
from features import cu_points  # même module que celui chargé par 04_lgbm

origin_base, pair_base = lgbm.origin_features, lgbm.pair_features


def phys_params(x, y):
    """Baisse entre chaque CU passé et le dernier = a·(√x_dernier − √x) + b·(x_dernier − x), a et b ≥ 0."""
    if len(x) < 3:
        return np.nan, np.nan  # trop peu de CU : LightGBM gère les valeurs manquantes
    A = np.column_stack([np.sqrt(x[-1]) - np.sqrt(x[:-1]), x[-1] - x[:-1]])
    (a, b), _ = nnls(A, y[:-1] - y[-1])
    return a, b


def origin_b15(history):
    f = origin_base(history)
    x, y = cu_points(history)
    f["phys_a"], f["phys_b"] = phys_params(x, y)  # a : part SEI (racine), b : part cyclage (linéaire)
    return f


def pair_b15(orig, target_efc):
    X = pair_base(orig, target_efc)
    e = orig["efc_cu"]
    X["drop_phys"] = orig["phys_a"] * (np.sqrt(e + X["h_cu"]) - np.sqrt(e)) + orig["phys_b"] * X["h_cu"]
    return X


lgbm.origin_features, lgbm.pair_features = origin_b15, pair_b15

if __name__ == "__main__":
    evaluer("B15 courbe physique", lgbm.fit_lgbm, lgbm.predict_lgbm)