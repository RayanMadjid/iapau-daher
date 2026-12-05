"""Protocole de validation commun à toute l'équipe.
Reproduit le calcul de evaluate_future_soh.py : une origine toutes les 8 lignes,
des cibles toutes les 8 lignes jusqu'à la fin, MAE moyennée par cellule."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES = json.loads((ROOT / "schema.json").read_text(encoding="utf-8-sig"))["features"]
FOLDS_PATH = ROOT / "exploration" / "folds.csv"
N_FOLDS = 5
SEED = 42


def load_train():
    df = pd.read_parquet(ROOT / "train.parquet")
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def make_folds(df):
    """Chaque cellule reçoit un numéro de pli (0 à 4). Fichier sauvegardé = même découpage pour tous."""
    if FOLDS_PATH.exists():
        return pd.read_csv(FOLDS_PATH, index_col="cell_id")["fold"]
    cells = df.groupby("cell_id")["domain_id"].first()
    rng = np.random.default_rng(SEED)
    fold = pd.Series(0, index=cells.index, name="fold")
    for _, ids in cells.groupby(cells):  # domaine par domaine
        shuffled = rng.permutation(ids.index.to_numpy())
        fold.loc[shuffled] = np.arange(len(shuffled)) % N_FOLDS
    fold.to_csv(FOLDS_PATH)
    return fold


def score(model, predict, df_test, stride=8):
    """MAE par cellule, calculée comme sur le serveur."""
    rows = []
    for cell_id, group in df_test.groupby("cell_id", sort=False):
        group = group.sort_values("point_index")
        efc = group["EFC"].to_numpy(float)
        truth = group["soh_pct"].to_numpy(float)
        history = group[FEATURES].reset_index(drop=True)  # soh_pct absent, comme sur le serveur
        cell_model = deepcopy(model)
        errors, count = 0.0, 0
        for origin in range(0, len(group), stride):
            targets = np.arange(origin + stride, len(group), stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            pred = np.asarray(predict(cell_model, history.iloc[: origin + 1].copy(), efc[targets]), float)
            errors += np.abs(pred - truth[targets]).sum()
            count += len(targets)
        if count:
            rows.append((cell_id, group["domain_id"].iloc[0], errors / count))
    return pd.DataFrame(rows, columns=["cell_id", "domain_id", "mae"])


def cross_validate(fit, predict, df, folds):
    """Pour chaque pli : entraîne sur les 4 autres, évalue sur celui-ci."""
    results = []
    for k in sorted(folds.unique()):
        is_test = df["cell_id"].isin(folds.index[folds == k])
        model = fit(df[~is_test])
        results.append(score(model, predict, df[is_test]))
    return pd.concat(results, ignore_index=True)


def report(name, per_cell):
    by_domain = per_cell.groupby("domain_id")["mae"].mean()
    detail = " | ".join(f"{d[-4:]} {m:.2f}" for d, m in by_domain.items())
    print(f"{name:25s} MAE macro {per_cell['mae'].mean():6.3f} | {detail}")