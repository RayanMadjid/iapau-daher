"""Étape 3 (complément) : la baseline GRU fournie, mesurée sur nos 5 plis.

On ne peut pas réutiliser weights.pt tel quel : il a été entraîné sur tout le train,
donc sur les batteries de chaque pli de test (score faussement bon). On ré-entraîne
le GRU pli par pli avec exactement la recette de train_gru_simple.py
(même graine, 3 époques, 128 paires par batterie), puis on prédit avec son submission.py.
"""
import importlib.util

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from validation import ROOT, load_train, make_folds, cross_validate, report

spec = importlib.util.spec_from_file_location("gru_submission", ROOT / "submissions" / "gru_simple" / "submission.py")
gru = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gru)

SEED = 20261116
EPOCHS = 3
PAIRS_PER_CELL = 128
BATCH_SIZE = 64


def fit_gru(train):
    """Recopie de train_gru_simple.main(), sur les seules batteries d'entraînement du pli."""
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train = train.sort_values(["cell_id", "point_index"])

    values = train[gru.FEATURES].astype("float32").replace([np.inf, -np.inf], np.nan)
    median = values.median().fillna(0)
    scale = values.fillna(median).std().fillna(1)
    scale = scale.where(scale > 1e-6, 1)
    model = gru.GRU()
    model.median.copy_(torch.from_numpy(median.to_numpy(np.float32)))
    model.scale.copy_(torch.from_numpy(scale.to_numpy(np.float32)))

    histories, horizons, targets = [], [], []
    for _, cell in train.groupby("cell_id", sort=False):
        if len(cell) < 2:
            continue
        x = cell[gru.FEATURES].to_numpy(dtype=np.float32)
        efc = cell["EFC"].to_numpy(dtype=float)
        soh = cell["soh_pct"].to_numpy(dtype=float)
        for origin in rng.integers(0, len(cell) - 1, size=PAIRS_PER_CELL):
            target = rng.integers(origin + 1, len(cell))
            distance = efc[target] - efc[origin]
            if np.isfinite(distance) and distance > 0 and np.isfinite(soh[target]):
                histories.append(gru.window(x, origin))
                horizons.append(gru.scale_horizon(distance))
                targets.append(soh[target])

    x = torch.from_numpy(np.stack(histories))
    h = torch.tensor(horizons, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(y)).split(BATCH_SIZE):
            loss = F.l1_loss(model.forecast(model.encode(x[batch]), h[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print(f"  pli entraîné sur {len(y)} paires", flush=True)
    return model.eval()


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    # Résultat (samedi 5 décembre) : MAE macro 4,594 | 4f3c 4,50 | 8ee9 4,75 | ddb3 5,57
    report("E. GRU fourni (ré-entraîné)", cross_validate(fit_gru, gru.predict, df, folds))
