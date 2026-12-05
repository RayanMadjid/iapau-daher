"""Réglage rapide des paramètres de la pente par batterie, sur les 5 plis communs.

Même calcul que validation.score (origine toutes les 8 lignes, cibles toutes les 8 lignes,
MAE moyennée par cellule), mais vectorisé pour tester beaucoup de réglages en quelques secondes.
Le score final du réglage retenu est revérifié avec validation.score dans 25_c_pente_validation.py.
"""
import itertools

import numpy as np
import pandas as pd

from pente import cu_points, fit
from validation import load_train, make_folds

STRIDE = 8
df = load_train()
folds = make_folds(df)


def prepare(cell):
    """Pour chaque origine : les CU connus à ce moment, puis les cibles et leurs vraies valeurs."""
    efc = cell["EFC"].to_numpy(float)
    truth = cell["soh_pct"].to_numpy(float)
    cu_e, cu_s = cu_points(cell)
    known = np.searchsorted(cu_e, cell["EFC_last_cu"].to_numpy(float), side="right")  # nb de CU connus
    origins = []
    for o in range(0, len(cell), STRIDE):
        t = np.arange(o + STRIDE, len(cell), STRIDE)
        t = t[efc[t] > efc[o]]
        if t.size:
            origins.append((known[o], efc[t], truth[t]))
    return cu_e, cu_s, origins


cells = {cid: (g["domain_id"].iloc[0], prepare(g)) for cid, g in df.groupby("cell_id")}
priors = {k: fit(df[~df["cell_id"].isin(folds.index[folds == k])])["prior_rate"] for k in range(5)}
print("Vitesse typique (médiane) par pli :", {k: round(v, 4) for k, v in priors.items()})


def rate_at(cu_e, cu_s, n, n_last):
    x, y = cu_e[:n][-n_last:], cu_s[:n][-n_last:]
    if len(x) < 2 or x[-1] <= x[0]:
        return np.nan, 0.0
    return -np.polyfit(x, y, 1)[0], x[-1] - x[0]


def drop(rate, h, damp):
    """Baisse prévue sur un horizon h. damp=None : linéaire ; sinon la vitesse s'amortit (h / (1 + h/damp))."""
    return rate * (h if damp is None else h / (1 + h / damp))


def evaluate(n_last, k_shrink, scale, damp=None):
    rows = []
    for cid, (dom, (cu_e, cu_s, origins)) in cells.items():
        prior = priors[folds[cid]]
        err, cnt = 0.0, 0
        for n, tgt_efc, tgt_truth in origins:
            rate, span = rate_at(cu_e, cu_s, n, n_last)
            rate = prior if not np.isfinite(rate) else (span * rate + k_shrink * prior) / (span + k_shrink)
            rate = max(rate, 0.0) * scale
            pred = cu_s[n - 1] - drop(rate, np.maximum(tgt_efc - cu_e[n - 1], 0), damp)
            err += np.abs(pred - tgt_truth).sum()
            cnt += len(tgt_efc)
        rows.append((dom[-4:], err / cnt))
    r = pd.DataFrame(rows, columns=["dom", "mae"])
    return r["mae"].mean(), r.groupby("dom")["mae"].mean()


results = []
# Grilles déjà explorées : n_last 2..99, k_shrink 0..200, scale 0.5..1.2, damp None/300/1000/3000.
GRID = itertools.product([2], [50, 75], [0.75, 0.8, 0.85, 0.9], [600, 800, 1000, 1300, 1700])
for n_last, k_shrink, scale, damp in GRID:
    mae, by_dom = evaluate(n_last, k_shrink, scale, damp)
    results.append({"n_last": n_last, "k_shrink": k_shrink, "scale": scale, "damp": damp,
                    "mae": mae, **by_dom.to_dict()})

res = pd.DataFrame(results).sort_values("mae")
print(res.head(15).round(3).to_string(index=False))
