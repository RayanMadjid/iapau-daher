"""Étape 4 : extrapolation de la pente propre à chaque batterie.

Idée : on lit dans l'historique les check-ups (CU) déjà mesurés, on en déduit la
vitesse de perte de SoH de la batterie (points par EFC), et on prolonge à partir
du dernier CU. Quand la batterie a trop peu de CU, on se rabat sur une vitesse
« typique » apprise sur les batteries d'entraînement (la médiane, robuste).
La pente prolongée telle quelle surestime la baisse aux longs horizons : on la
réduit (scale) et on l'amortit avec l'horizon (damp).

Ce module sert à la fois à la validation (exploration/) et à la soumission :
il ne dépend que de numpy et pandas.
"""
import numpy as np
import pandas as pd

# Réglage retenu avec 24_c_pente_reglage.py (MAE macro ≈ 5,66 sur les 5 plis, plateau 5,64–5,73).
DEFAULTS = {
    "prior_rate": 0.037,  # vitesse typique (points de SoH par EFC), recalculée par fit()
    "n_last": 2,          # pente entre les 2 derniers CU : la vitesse récente compte le plus
    "k_shrink": 50.0,     # confiance : plus c'est grand, plus on reste près de prior_rate
    "scale": 0.85,        # multiplicateur global de la pente
    "damp": 800.0,        # amortissement : la baisse ralentit avec l'horizon, h / (1 + h / damp)
}


def cu_points(history):
    """Liste des CU distincts vus dans l'historique : (EFC du CU, SoH du CU)."""
    efc = pd.to_numeric(history["EFC_last_cu"], errors="coerce").to_numpy(float)
    soh = pd.to_numeric(history["soh_last_cu"], errors="coerce").to_numpy(float)
    ok = np.isfinite(efc) & np.isfinite(soh)
    if not ok.any():
        return np.empty(0), np.empty(0)
    pts = pd.DataFrame({"efc": efc[ok], "soh": soh[ok]}).drop_duplicates("efc", keep="last")
    return pts["efc"].to_numpy(), pts["soh"].to_numpy()


def cell_rate(efc, soh, n_last):
    """Pente (perte de SoH par EFC) sur les n_last derniers CU, et l'étendue en EFC couverte."""
    if len(efc) < 2:
        return np.nan, 0.0
    x, y = efc[-n_last:], soh[-n_last:]
    span = float(x[-1] - x[0])
    if span <= 0:
        return np.nan, 0.0
    slope = np.polyfit(x, y, 1)[0]
    return float(-slope), span


def fit(train, n_last=DEFAULTS["n_last"]):
    """Apprend la vitesse typique : médiane des vitesses par batterie (entre premier et dernier CU)."""
    rates = []
    for _, cell in train.groupby("cell_id"):
        efc, soh = cu_points(cell)
        if len(efc) >= 2 and efc[-1] > efc[0]:
            rates.append((soh[0] - soh[-1]) / (efc[-1] - efc[0]))
    params = dict(DEFAULTS)
    params["prior_rate"] = float(np.median(rates)) if rates else DEFAULTS["prior_rate"]
    params["n_last"] = n_last
    return params


def predict(params, history, target_efc):
    target_efc = np.asarray(target_efc, float)
    efc, soh = cu_points(history)
    if len(efc) == 0:  # aucun CU : on part de 100 % au premier EFC connu
        last_efc = float(pd.to_numeric(history["EFC"], errors="coerce").iloc[0])
        last_soh = 100.0
        rate, span = np.nan, 0.0
    else:
        last_efc, last_soh = efc[-1], soh[-1]
        rate, span = cell_rate(efc, soh, params["n_last"])

    prior = params["prior_rate"]
    if np.isfinite(rate):
        w = span / (span + params["k_shrink"])  # plus la pente couvre d'EFC, plus on lui fait confiance
        rate = w * rate + (1 - w) * prior
    else:
        rate = prior
    rate = max(rate, 0.0) * params["scale"]  # le SoH ne remonte pas

    horizon = np.maximum(target_efc - last_efc, 0.0)  # depuis le dernier CU, pas depuis l'origine
    pred = last_soh - rate * horizon / (1.0 + horizon / params["damp"])
    return np.nan_to_num(pred, nan=last_soh, posinf=last_soh, neginf=0.0)
