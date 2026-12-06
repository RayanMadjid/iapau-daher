"""B17 — Hypothèse : apprendre la VITESSE moyenne de baisse (points/EFC) au lieu de la baisse, puis
multiplier par l'horizon, aide aux longs horizons, où les arbres n'extrapolent pas.
Pondération par l'horizon : |vitesse prédite − vraie| × h = |baisse prédite − vraie|,
donc le modèle optimise toujours la MAE sur le SoH, comme le score."""
import importlib

import lightgbm as lgb
import numpy as np
from banc import evaluer

lgbm = importlib.import_module("04_lgbm")  # référence : B14


def fit_vitesse(train):
    X, y, w = lgbm.build_pairs(train)
    h = np.maximum(X["h_cu"].to_numpy(float), 1.0)  # horizon depuis le dernier CU, jamais nul
    poids = w * h
    print(f"  entraînement (cible vitesse) sur {len(X)} paires, {X.shape[1]} features", flush=True)
    model = lgb.LGBMRegressor(n_estimators=lgbm.N_TREES, **lgbm.PARAMS)
    model.fit(X, y / h, sample_weight=poids / poids.mean())
    return model


def predict_vitesse(model, history, target_efc):
    orig = lgbm.origin_features(history)
    X = lgbm.pair_features(orig, target_efc)[model.feature_name_]
    h = np.maximum(X["h_cu"].to_numpy(float), 1.0)
    return orig["soh_cu"] - np.maximum(model.predict(X) * h, 0.0)


if __name__ == "__main__":
    evaluer("B17 cible = vitesse de baisse", fit_vitesse, predict_vitesse)