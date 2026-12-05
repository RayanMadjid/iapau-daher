from pathlib import Path

import lightgbm as lgb
import numpy as np
from features import origin_features, pair_features  # même code qu'à l'entraînement

HERE = Path(__file__).resolve().parent


def load_model():
    return lgb.Booster(model_file=str(HERE / "model.txt"))


def predict(model, history_df, target_efc):
    orig = origin_features(history_df)
    X = pair_features(orig, target_efc)[model.feature_name()]
    drop = model.predict(X)
    pred = orig["soh_cu"] - np.maximum(drop, 0.0)
    return np.nan_to_num(pred, nan=orig["soh_cu"])  # filet de sécurité : jamais de NaN