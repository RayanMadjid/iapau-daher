import numpy as np
from validation import load_train, make_folds, cross_validate, report


# Baseline A : persistance — le SoH futur reste égal au dernier CU mesuré
def fit_persistance(train):
    return None  # rien à apprendre


def predict_persistance(model, history, target_efc):
    return np.full(len(target_efc), history["soh_last_cu"].iloc[-1])


# Baseline B : mean_rate fournie, ré-entraînée uniquement sur les 4 plis d'entraînement
def fit_mean_rate(train):
    rates = []
    for _, cell in train.groupby("cell_id"):
        dx = np.diff(cell["EFC"].to_numpy(float))
        dy = np.diff(cell["soh_pct"].to_numpy(float))
        ok = dx > 0
        if ok.any():
            rates.append(np.mean(-dy[ok] / dx[ok]))
    return float(np.mean(rates))


def predict_mean_rate(rate, history, target_efc):
    last = history.iloc[-1]
    return last["soh_last_cu"] - rate * (np.asarray(target_efc) - last["EFC_last_cu"])


df = load_train()
folds = make_folds(df)
print("Cellules par pli :", folds.value_counts().sort_index().to_dict())
report("A. persistance", cross_validate(fit_persistance, predict_persistance, df, folds))
report("B. mean_rate", cross_validate(fit_mean_rate, predict_mean_rate, df, folds))