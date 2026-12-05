"""Le GRU fourni face à un domaine jamais vu, et le mélange GRU + pente.

Le GRU (4,59) bat la pente (5,66) en moyenne, mais pas sur tous les domaines :
GRU 4f3c 4,50 | 8ee9 4,75 | ddb3 5,57 — pente 4f3c 5,81 | 8ee9 4,43 | ddb3 4,65.
Deux questions : le GRU généralise-t-il à un domaine inconnu ? Le mélange des deux fait-il mieux ?
"""
import importlib

import pente
from validation import load_train, make_folds, cross_validate, report

gru_c = importlib.import_module("26_c_gru")  # sa validation ne se lance pas à l'import
fit_gru, predict_gru = gru_c.fit_gru, gru_c.gru.predict

W_GRU = 0.5


def fit_mix(train):
    return fit_gru(train), pente.fit(train)


def predict_mix(models, history, target_efc):
    g, p = models
    return W_GRU * predict_gru(g, history.copy(), target_efc) + (1 - W_GRU) * pente.predict(p, history, target_efc)


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    domain_folds = df.groupby("cell_id")["domain_id"].first()

    # Résultats (samedi 5 décembre) :
    # E. GRU (domaine exclu)      5,931 | 4f3c 6,00 | 8ee9 5,25 | ddb3 5,55
    # F. 50 % GRU + 50 % pente    4,619 | 4f3c 4,65 | 8ee9 4,18 | ddb3 4,57
    # F. mélange (domaine exclu)  5,371 | 4f3c 5,49 | 8ee9 4,29 | ddb3 4,63
    report("E. GRU (domaine exclu)", cross_validate(fit_gru, predict_gru, df, domain_folds))
    report("F. 50 % GRU + 50 % pente", cross_validate(fit_mix, predict_mix, df, folds))
    report("F. mélange (domaine exclu)", cross_validate(fit_mix, predict_mix, df, domain_folds))
