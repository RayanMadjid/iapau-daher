"""Analyse bonus (L6) : efficacité en données, la question centrale du sujet Daher.

Question : avec combien de batteries d'entraînement le modèle reste-t-il bon ?
Protocole :
- les 5 plis communs (folds.csv) : chaque batterie est testée une fois, par un modèle qui ne l'a jamais vue ;
- pour chaque pli, on ne garde qu'une fraction des batteries d'entraînement (10 %, 25 %, 50 %),
  tirée domaine par domaine (au moins 1 batterie par domaine), avec 3 tirages différents ;
- on compare le LightGBM (recette de exploration/04_lgbm.py) et la pente par batterie (sans ML).
  Le test, lui, ne change pas : toujours les mêmes batteries, le même calcul que le serveur.
Le point 100 % est le score déjà mesuré : LightGBM 2,984, pente 5,660.

Dépend de mes_soumissions/lgbm/features.py (Kaouthar). Résultats détaillés : exploration/figures/efficacite_donnees_par_batterie.csv (graphique : 29_c_figures.py).

Résultats (samedi 5 décembre, MAE macro, moyenne de 3 tirages [min-max]) :
  batteries   LightGBM             pente
  11 (10 %)   5,23 [4,94-5,40]     5,85 [5,84-5,87]
  26 (25 %)   4,24 [4,04-4,41]     5,71 [5,63-5,78]
  52 (50 %)   3,61 [3,48-3,74]     5,68 [5,67-5,70]
  105 (100 %) 2,98                 5,66
Le LightGBM ne plafonne pas (environ -0,6 point par doublement) ; la pente n'apprend presque rien des données.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import pente
from validation import ROOT, FEATURES, load_train, make_folds, score

sys.path.insert(0, str(ROOT / "mes_soumissions" / "lgbm"))
from features import origin_features, pair_features  # noqa: E402

# Recette de exploration/04_lgbm.py, recopiée ici : importer ce script relancerait sa validation complète.
ORIGIN_STRIDE = 16
TARGET_STRIDE = 8
N_TREES = 400
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=3)

FRACTIONS = [0.10, 0.25, 0.50]
SEEDS = [0, 1, 2]
FULL = {"lightgbm": 2.984, "pente": 5.660}  # 100 % des batteries, mesuré avec 04_lgbm.py et 25_c_pente_validation.py


def build_pairs(train):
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
            cell_y.append(orig["soh_cu"] - soh[t])
        if cell_X:
            X = pd.concat(cell_X, ignore_index=True)
            Xs.append(X)
            ys.append(np.concatenate(cell_y))
            ws.append(np.full(len(X), 1.0 / len(X)))
    w = np.concatenate(ws)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), w / w.mean()


def fit_lgbm(train):
    X, y, w = build_pairs(train)
    model = lgb.LGBMRegressor(n_estimators=N_TREES, **PARAMS)
    model.fit(X, y, sample_weight=w)
    return model


def predict_lgbm(model, history, target_efc):
    orig = origin_features(history)
    drop = model.predict(pair_features(orig, target_efc)[model.feature_name_])
    return orig["soh_cu"] - np.maximum(drop, 0.0)


def subsample(train, frac, seed):
    """Garde une fraction des batteries, domaine par domaine (au moins une par domaine)."""
    cells = train.groupby("cell_id")["domain_id"].first()
    rng = np.random.default_rng(seed)
    keep = []
    for _, ids in cells.groupby(cells):
        n = max(1, int(round(frac * len(ids))))
        keep.extend(rng.choice(ids.index.to_numpy(), size=n, replace=False))
    return train[train["cell_id"].isin(keep)]


def run(fold, frac, seed):
    df = load_train()
    folds = make_folds(df)
    is_test = df["cell_id"].isin(folds.index[folds == fold])
    train = subsample(df[~is_test], frac, seed)
    n_cells = train["cell_id"].nunique()
    out = []
    for name, fit, predict in [("lightgbm", fit_lgbm, predict_lgbm), ("pente", pente.fit, pente.predict)]:
        res = score(fit(train), predict, df[is_test])
        res = res.assign(model=name, frac=frac, seed=seed, fold=fold, n_train_cells=n_cells)
        out.append(res)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    start = time.time()
    jobs = [(f, fr, s) for fr in FRACTIONS for s in SEEDS for f in range(5)]
    print(f"{len(jobs)} entraînements (5 plis x {len(FRACTIONS)} fractions x {len(SEEDS)} tirages)", flush=True)
    parts = Parallel(n_jobs=5, verbose=5)(delayed(run)(*j) for j in jobs)
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(ROOT / "exploration" / "figures" / "efficacite_donnees_par_batterie.csv", index=False)

    # Un score par (modèle, fraction, tirage) = moyenne sur les 131 batteries ; puis moyenne et écart entre tirages.
    per_seed = res.groupby(["model", "frac", "seed"])["mae"].mean()
    summary = per_seed.groupby(["model", "frac"]).agg(["mean", "min", "max"]).round(3)
    cells = res.groupby(["frac", "seed", "fold"])["n_train_cells"].first().groupby("frac").mean().round(0)
    by_dom = res.groupby(["model", "frac", "domain_id"])["mae"].mean().unstack().round(2)
    by_dom.columns = [c[-4:] for c in by_dom.columns]
    print("\nBatteries d'entraînement par pli :", cells.to_dict(), "(100 % ≈ 105)")
    print("\nMAE macro selon la fraction (moyenne et étendue sur 3 tirages) :")
    print(summary.to_string())
    print("\nPar domaine (moyenne des 3 tirages) :")
    print(by_dom.to_string())
    print(f"\nPoint 100 % : {FULL}")
    print(f"Durée : {time.time() - start:.0f} s")
