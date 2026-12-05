import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from validation import ROOT, FEATURES, load_train, make_folds, cross_validate, report

sys.path.insert(0, str(ROOT / "mes_soumissions" / "lgbm"))
from features import origin_features, pair_features

ORIGIN_STRIDE = 16  # une origine toutes les 16 lignes (le serveur : 8) pour aller plus vite
TARGET_STRIDE = 8   # comme le serveur
N_TREES = 400
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def build_pairs(train):
    """Fabrique les exemples (features, baisse réelle, poids) à partir des batteries d'entraînement."""
    Xs, ys, ws = [], [], []
    for _, cell in train.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        efc = cell["EFC"].to_numpy(float)
        soh = cell["soh_pct"].to_numpy(float)
        hist = cell[FEATURES]
        cell_X, cell_y = [], []
        for o in range(0, len(cell), ORIGIN_STRIDE):
            t = np.arange(o + TARGET_STRIDE, len(cell), TARGET_STRIDE)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            orig = origin_features(hist.iloc[: o + 1])
            cell_X.append(pair_features(orig, efc[t]))
            cell_y.append(orig["soh_cu"] - soh[t])  # la baisse réelle depuis le dernier CU
        if cell_X:
            X = pd.concat(cell_X, ignore_index=True)
            Xs.append(X)
            ys.append(np.concatenate(cell_y))
            ws.append(np.full(len(X), 1.0 / len(X)))  # chaque batterie pèse autant
    w = np.concatenate(ws)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), w / w.mean()


def fit_lgbm(train):
    X, y, w = build_pairs(train)
    print(f"  entraînement sur {len(X)} paires, {X.shape[1]} features", flush=True)
    model = lgb.LGBMRegressor(n_estimators=N_TREES, **PARAMS)
    model.fit(X, y, sample_weight=w)
    return model


def predict_lgbm(model, history, target_efc):
    orig = origin_features(history)
    X = pair_features(orig, target_efc)[model.feature_name_]
    drop = model.predict(X)
    return orig["soh_cu"] - np.maximum(drop, 0.0)  # le SoH ne remonte pas


if __name__ == "__main__":  # l'import par un autre script ne relance pas la validation
    df = load_train()
    folds = make_folds(df)
    report("D. LightGBM", cross_validate(fit_lgbm, predict_lgbm, df, folds))