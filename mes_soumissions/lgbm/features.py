"""Calcul des features : utilisé à l'entraînement ET dans submission.py (même code partout)."""
import numpy as np
import pandas as pd

WINDOW = 32  # nombre de cycles récents qui décrivent les conditions d'usage
USAGE = ["t_mean", "t_max", "soc_mean", "soc_std", "i_rms", "rest_fraction", "duration_hours", "v_mean"]
CUMUL = ["high_soc_hours_cumulative", "hot_hours_cumulative",
         "cold_hours_cumulative", "high_c_rate_hours_cumulative"]
EA_SUR_R = 50000 / 8.314  # énergie d'activation typique de la SEI (~50 kJ/mol) divisée par R
T_REF = 298.15            # 25 °C, en kelvins

def cu_points(history):
    """Retrouve tous les CU passés à partir des colonnes EFC_last_cu / soh_last_cu."""
    cu = history[["EFC_last_cu", "soh_last_cu"]].apply(pd.to_numeric, errors="coerce").dropna()
    cu = cu.drop_duplicates("EFC_last_cu")
    return cu["EFC_last_cu"].to_numpy(float), cu["soh_last_cu"].to_numpy(float)


def slope(x, y, k):
    """Vitesse de baisse (points de SoH par EFC) sur les k derniers CU."""
    xs, ys = x[-k:], y[-k:]
    if len(xs) < 2 or xs[-1] - xs[0] <= 0:
        return np.nan  # pas assez de CU : LightGBM sait gérer les valeurs manquantes
    return -np.polyfit(xs, ys, 1)[0]


def origin_features(history):
    """Décrit l'état de la batterie à l'origine (dernière ligne de l'historique)."""
    last = history.iloc[-1]
    x, y = cu_points(history)
    if len(x) == 0:  # aucun CU : on suppose une batterie neuve
        x, y = np.array([0.0]), np.array([100.0])
    efc = float(last["EFC"])
    recent = history.tail(WINDOW)
    f = {
        "efc_origin": efc,
        "age_days": float(last["age_days"]),
        "soh_cu": y[-1],
        "efc_cu": x[-1],
        "n_cu": len(x),
        "slope_2": slope(x, y, 2),
        "slope_4": slope(x, y, 4),
        "slope_all": slope(x, y, len(x)),
        "days_per_efc": float(last["age_days"]) / max(efc, 1.0),
    }
    for c in USAGE:
        f[f"{c}_recent"] = float(pd.to_numeric(recent[c], errors="coerce").mean())
    for c in CUMUL:
        f[f"{c}_per_efc"] = float(last[c]) / max(efc, 1.0)
    soc, dsoc = f["soc_mean_recent"], f["soc_std_recent"]
    f["soc_haut_est"] = soc + 2 * dsoc  # haut de la fenêtre : cathode NMC + SEI
    f["soc_bas_est"] = soc - 2 * dsoc   # bas de la fenêtre : silicium de l'anode
    arrhenius = np.exp(-EA_SUR_R * (1 / (f["t_mean_recent"] + 273.15) - 1 / T_REF))
    f["stress_sei"] = arrhenius * max(f["soc_haut_est"], 0.0)                       # chaud ET chargé
    f["stress_plating"] = f["cold_hours_cumulative_per_efc"] * f["i_rms_recent"]  # froid ET courant
    return f


def pair_features(orig, target_efc):
    """Une ligne par cible : l'état à l'origine + les horizons."""
    target_efc = np.asarray(target_efc, float)
    X = pd.DataFrame([orig] * len(target_efc))
    X["h_cu"] = target_efc - orig["efc_cu"]
    X["h_origin"] = target_efc - orig["efc_origin"]
    X["drop_lin2"] = orig["slope_2"] * X["h_cu"]  # baisse prévue par la vitesse récente
    return X