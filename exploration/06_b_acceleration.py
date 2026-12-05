"""B1 — Hypothèse : comparer la vitesse récente à l'ancienne aide à anticiper le genou."""
import importlib

import numpy as np
from validation import load_train, make_folds, cross_validate, report

lgbm = importlib.import_module("04_lgbm")
origin_features_base = lgbm.origin_features


def origin_features_b1(history):
    f = origin_features_base(history)
    s2, s4, sall = f["slope_2"], f["slope_4"], f["slope_all"]
    f["accel_2_vs_all"] = s2 - sall  # > 0 : la batterie se dégrade plus vite qu'en moyenne sur sa vie
    f["ratio_2_vs_4"] = s2 / s4 if np.isfinite(s4) and s4 > 1e-6 else np.nan
    return f


lgbm.origin_features = origin_features_b1  # 04_lgbm utilisera cette version

if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    report("B1. + accélération", cross_validate(lgbm.fit_lgbm, lgbm.predict_lgbm, df, folds))
