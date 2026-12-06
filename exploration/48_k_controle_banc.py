"""Contrôle : la référence B14, sans aucune modification, passée dans le même banc.
Sans ce contrôle, on ne sait pas si un écart de transfert vient de l'idée testée
ou d'une différence de protocole avec les chiffres du journal."""
import importlib

from banc import evaluer

lgbm = importlib.import_module("04_lgbm")

if __name__ == "__main__":
    evaluer("Contrôle B14 (aucune modification)", lgbm.fit_lgbm, lgbm.predict_lgbm)