"""Soumission « pente par batterie » : extrapolation amortie de la vitesse de perte mesurée aux CU.

Fichiers du dossier :
- pente.py      : le modèle (copie de exploration/pente.py, faite par exploration/28_c_pente_soumission.py) ;
- weights.json  : les paramètres appris sur le train (vitesse typique + réglages) ;
- requirements.txt : numpy et pandas uniquement.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Chargement de pente.py par son chemin : pas de dépendance au sys.path du serveur.
_spec = importlib.util.spec_from_file_location("pente_submission", HERE / "pente.py")
pente = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pente)


def load_model():
    # Un simple dict de paramètres : copy.deepcopy fonctionne, aucun état global.
    return json.loads((HERE / "weights.json").read_text(encoding="utf-8"))


def predict(model, history_df, target_efc):
    try:
        pred = pente.predict(model, history_df, target_efc)
    except Exception:  # filet de sécurité : persistance du dernier CU, sinon 100 %
        soh = np.nan
        if "soh_last_cu" in history_df and len(history_df):
            soh = float(pd.to_numeric(history_df["soh_last_cu"], errors="coerce").iloc[-1])
        pred = np.full(len(target_efc), soh if np.isfinite(soh) else 100.0)
    return np.asarray(pred, dtype=float).reshape(-1)
