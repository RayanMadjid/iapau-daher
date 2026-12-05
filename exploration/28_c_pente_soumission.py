"""Soumission de secours « pente par batterie » (5,66), hors de mes_soumissions/ (réservé à Kaouthar).

Entraîne la pente sur tout le train et prépare exploration/soumission_pente/ :
- écrit les paramètres appris dans weights.json ;
- recopie exploration/pente.py dans le dossier, pour que la soumission soit autonome
  (une seule source de vérité : le module utilisé en validation).
Test officiel : python evaluate_submissions.py --data-dir local_test --submissions <dossier contenant soumission_pente>
"""
import json
import shutil

import pente
from validation import ROOT, load_train

OUT = ROOT / "exploration" / "soumission_pente"


def main():
    params = pente.fit(load_train())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    shutil.copy(ROOT / "exploration" / "pente.py", OUT / "pente.py")
    print(f"Paramètres → {OUT / 'weights.json'} : {params}")


if __name__ == "__main__":
    main()
