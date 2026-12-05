"""Score de la pente par batterie avec le protocole commun (validation.py), comme pour les baselines."""
import pente
from validation import load_train, make_folds, cross_validate, report

# Résultats (samedi 5 décembre) :
# C. pente par batterie     5,660 | 4f3c 5,81 | 8ee9 4,43 | ddb3 4,65
# C. pente (domaine exclu)  5,788 | 4f3c 5,96 | 8ee9 4,44 | ddb3 4,61
df = load_train()
folds = make_folds(df)
report("C. pente par batterie", cross_validate(pente.fit, pente.predict, df, folds))

# Généralisation : chaque domaine est testé par un modèle entraîné sur les deux autres seulement.
domain_folds = df.groupby("cell_id")["domain_id"].first()
report("C. pente (domaine exclu)", cross_validate(pente.fit, pente.predict, df, domain_folds))
