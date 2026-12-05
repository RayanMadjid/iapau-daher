import numpy as np
import pandas as pd


def load_model():
    return {}  # rien à charger : cette règle n'apprend rien


def predict(model, history_df, target_efc):
    soh = pd.to_numeric(history_df["soh_last_cu"], errors="coerce").iloc[-1]
    if not np.isfinite(soh):  # cas de secours : aucun CU encore mesuré
        soh = 100.0
    return np.full(len(target_efc), float(soh))