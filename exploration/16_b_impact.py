"""B8 — Énergie et émissions de l'entraînement complet (critère environnemental).

À lancer seul sur la machine : d'autres calculs en parallèle fausseraient la mesure.
codecarbon estime l'énergie à partir de la puissance du processeur : c'est un ordre de grandeur.
On mesure la référence, puis la combinaison retenue (B6 + B3), sur les 131 batteries.
"""
import importlib
import time

from codecarbon import EmissionsTracker
from validation import load_train

lgbm = importlib.import_module("04_lgbm")


def mesure(nom, df):
    tracker = EmissionsTracker(project_name="daher_lgbm", log_level="error", save_to_file=False)
    tracker.start()
    t0 = time.time()
    lgbm.fit_lgbm(df)
    emissions = tracker.stop()  # en kg CO2eq
    energie_wh = tracker.final_emissions_data.energy_consumed * 1000
    print(f"{nom:20s} : {time.time() - t0:5.0f} s | {energie_wh:6.2f} Wh | {emissions * 1000:6.3f} g CO2eq", flush=True)


if __name__ == "__main__":
    df = load_train()
    mesure("Référence", df)
    importlib.import_module("11_b_combinaison")  # applique B6 + B3 à lgbm
    mesure("Combinaison B6 + B3", df)
