"""Entraîne la pente par batterie sur tout le train et prépare le dossier de soumission.

- écrit les paramètres appris dans mes_soumissions/pente/weights.json ;
- recopie exploration/pente.py dans le dossier, pour que la soumission soit autonome
  (une seule source de vérité : le module utilisé en validation).
"""
from pathlib import Path
import json
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "exploration"))
import pente  # noqa: E402

OUT = ROOT / "mes_soumissions" / "pente"


def main():
    train = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    params = pente.fit(train)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    shutil.copy(ROOT / "exploration" / "pente.py", OUT / "pente.py")
    print(f"Paramètres → {OUT / 'weights.json'} : {params}")


if __name__ == "__main__":
    main()
