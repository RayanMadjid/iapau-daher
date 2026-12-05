"""Fabrique un faux serveur local : les cellules du pli 0 deviennent un test.parquet."""
import shutil

import numpy as np
from validation import ROOT, load_train, make_folds, score, report

df = load_train()
folds = make_folds(df)
test = df[df["cell_id"].isin(folds.index[folds == 0])]

out = ROOT / "local_test"
out.mkdir(exist_ok=True)
test.to_parquet(out / "test.parquet", index=False)
shutil.copy(ROOT / "schema.json", out / "schema.json")
print(f"{test['cell_id'].nunique()} cellules écrites dans {out}")


# Score calculé par notre module : il doit être identique à celui du script officiel
def predict_persistance(model, history, target_efc):
    return np.full(len(target_efc), history["soh_last_cu"].iloc[-1])


report("Persistance pli 0 (nous)", score(None, predict_persistance, test))