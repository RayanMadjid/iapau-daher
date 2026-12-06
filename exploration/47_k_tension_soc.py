"""B16 — Hypothèse (Mathilde Motard) : la tension renseigne sur l'état de la batterie. À SoC égal, la
tension moyenne dérive quand la batterie s'use. On la compare à celle du début de vie de la même batterie :
une grandeur relative, donc indépendante de la chimie (NMC ou NCA) et de la taille de la cellule."""
import importlib

import numpy as np
import pandas as pd
from banc import evaluer

lgbm = importlib.import_module("04_lgbm")  # référence : B14
origin_base = lgbm.origin_features
I_MIN = 0.1  # cycles presque au repos exclus, comme pour la résistance


def med(a):
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else np.nan


def tension_features(history):
    num = lambda c: pd.to_numeric(history[c], errors="coerce").to_numpy(float)
    v, s, i, efc = num("v_mean"), num("soc_mean"), num("i_std"), num("EFC")
    ok = np.isfinite(v) & np.isfinite(s) & (i > I_MIN)
    ref = ok & (efc >= 20) & (efc <= 120)  # début de vie, après le rodage
    if ref.sum() < 16:
        ref = ok & (np.arange(len(v)) < 64)
    if ref.sum() < 8:
        return np.nan, np.nan
    if np.ptp(s[ref]) >= 0.05:  # le SoC varie assez : droite tension = f(SoC)
        beta, alpha = np.polyfit(s[ref], v[ref], 1)
    else:                        # SoC presque fixe : simple niveau de référence
        beta, alpha = 0.0, float(np.median(v[ref]))
    ecart = np.where(ok, v - (alpha + beta * s), np.nan)  # en volts, à SoC égal
    recent, avant = med(ecart[-32:]), med(ecart[-64:-32])
    return recent, recent - avant


def origin_b16(history):
    f = origin_base(history)
    f["v_ecart_soc"], f["v_ecart_tendance"] = tension_features(history)
    return f


lgbm.origin_features = origin_b16

if __name__ == "__main__":
    evaluer("B16 tension à SoC égal", lgbm.fit_lgbm, lgbm.predict_lgbm)