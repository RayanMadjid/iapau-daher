# Journal des expériences — Data Challenge Daher

Une fiche par expérience, même quand elle échoue. Chacun ajoute ses fiches, personne n'en supprime.
Tous les scores : MAE macro par cellule, sur les 5 plis communs (`exploration/folds.csv`) sauf mention contraire.

---

## C-a — Pente par batterie, sans ML (Louis, sam. vers 13 h)

**Ce qu'on fait :** `exploration/pente.py` lit les CU passés dans l'historique, calcule la vitesse de perte sur les 2 derniers CU et la prolonge depuis le dernier CU. Trois garde-fous : mélange avec la vitesse médiane du train quand la batterie a peu de recul (`k_shrink` = 50 EFC), vitesse réduite (× 0,85), baisse amortie avec l'horizon (h / (1 + h/800)). Réglages choisis dans `24_c_pente_reglage.py` (~190 combinaisons), score vérifié dans `25_c_pente_validation.py`.
**Pourquoi :** la persistance ne prévoit aucune baisse, `mean_rate` la même pour toutes, alors que les vitesses varient de 0,006 à 0,39 point/EFC selon la batterie (facteur 60).
**Hypothèse (écrite avant) :** une vitesse propre à chaque batterie fait nettement mieux que la persistance (11,07).
**Observation :** MAE macro 5,660 | 4f3c 5,81 | 8ee9 4,43 | ddb3 4,65. Domaine exclu : 5,788. Script officiel sur le pli 0 : 6,00 (persistance 11,39), statut ok. Les meilleurs réglages forment un plateau (5,64–5,73) : résultat peu sensible aux réglages.
**Conclusion :** gardé comme soumission de secours (`exploration/soumission_pente/`, généré par `28_c_pente_soumission.py`). Sans amortissement, la droite surestime la baisse aux longs horizons (8,07 au lieu de 5,69).
**Question ouverte :** l'amortissement est un constat empirique ; il rend la pente trop optimiste pour les batteries qui font un genou.

## C-b — GRU fourni, ré-entraîné pli par pli (Louis, sam. vers 13 h 40)

**Ce qu'on fait :** `26_c_gru.py` ré-entraîne le GRU de `submissions/gru_simple` sur les 4 plis d'entraînement, avec exactement la recette de `train_gru_simple.py` (graine, 3 époques, 128 paires par batterie). Les poids fournis ne sont pas utilisés : ils ont vu toutes les batteries.
**Pourquoi :** c'est la seule baseline fournie que l'équipe n'avait pas mesurée (étape 3 du cahier des charges).
**Hypothèse (écrite avant) :** entraînement très léger, il ne battra probablement pas la pente (5,66).
**Observation :** MAE macro 4,594 | 4f3c 4,50 | 8ee9 4,75 | ddb3 5,57. Domaine exclu : 5,931.
**Conclusion :** hypothèse fausse : il bat la pente sur le gros domaine. Mais il est battu par le LightGBM (2,98) partout et s'effondre sur un domaine jamais vu. Rejeté.

## C-c — Mélange 50 % GRU + 50 % pente (Louis, sam. vers 13 h 50)

**Ce qu'on fait :** `27_c_gru_pente_melange.py` fait la moyenne des deux prédictions.
**Pourquoi :** le GRU est meilleur sur 4f3c, la pente sur 8ee9 et ddb3 : leurs erreurs semblent complémentaires.
**Hypothèse (écrite avant) :** le mélange bat chacun des deux.
**Observation :** MAE macro 4,619 | 4f3c 4,65 | 8ee9 4,18 | ddb3 4,57. Domaine exclu : 5,371.
**Conclusion :** pas mieux que le GRU seul en domaine connu, un peu plus robuste en domaine exclu. Rejeté (le LightGBM domine).
**Question ouverte :** un mélange LightGBM + pente pourrait-il gagner en domaine exclu sans perdre en domaine connu ? (piste pour B)

## C2 — Transfert vers un domaine jamais vu (Louis, sam. vers 14 h)

**Ce qu'on fait :** `21_c_transfert.py` : LightGBM (recette `04_lgbm.py`) entraîné sur 2 domaines, testé sur le 3e. Figure : `exploration/figures/transfert_domaines.png`.
**Pourquoi :** axe « transfert vers une nouvelle cellule » du sujet ; le test serveur peut contenir des domaines en d'autres proportions.
**Hypothèse (écrite avant) :** le LightGBM perd en domaine jamais vu, comme le GRU (4,59 → 5,93) ; question ouverte : reste-t-il devant la pente (5,79) ?
**Observation :**

| Domaine testé | 4f3c | 8ee9 | ddb3 | Macro |
|---|---|---|---|---|
| LightGBM, domaine connu | 2,86 | 3,83 | 3,92 | 2,984 |
| LightGBM, jamais vu | 5,57 | 4,85 | 4,22 | 5,431 |
| Pente, jamais vu | 5,96 | 4,44 | 4,61 | 5,788 |
| GRU, jamais vu | 6,00 | 5,25 | 5,55 | 5,931 |

**Conclusion :** l'avance du LightGBM fond (5,43) mais il reste le meilleur au global. Sur 8ee9, la pente fait mieux (4,44 contre 4,85). Attention : « 4f3c jamais vu » n'est appris que sur 16 batteries ; C4 montre que la chute vient surtout du manque de données (≈ 5,20 sur 4f3c avec ~11 batteries des 3 domaines). Le vrai coût d'un domaine inconnu : +1,0 point sur 8ee9, +0,3 sur ddb3.
**Question ouverte :** quelles features sont propres à un domaine (et nuisent au transfert) ? → C1.

## C4 — Efficacité en données (Louis, sam. vers 14 h)

**Ce qu'on fait :** `23_c_efficacite_donnees.py` : mêmes 5 plis de test, mais on n'entraîne que sur 10 %, 25 % ou 50 % des batteries d'entraînement, tirées domaine par domaine (au moins une par domaine), 3 tirages par fraction. LightGBM (recette `04_lgbm.py`) et pente comparés. Figure : `exploration/figures/efficacite_donnees.png`, détail par batterie : `figures/efficacite_donnees_par_batterie.csv`.
**Pourquoi :** question centrale du sujet Daher : obtenir de bons résultats avec moins de données.
**Hypothèse (écrite avant) :** le LightGBM se dégrade avec peu de batteries ; on cherche à partir de quand la courbe s'aplatit.
**Observation :**

| Batteries par pli | LightGBM (min–max sur 3 tirages) | Pente |
|---|---|---|
| 11 (10 %) | 5,23 (4,94–5,40) | 5,85 |
| 26 (25 %) | 4,24 (4,04–4,41) | 5,71 |
| 52 (50 %) | 3,61 (3,48–3,74) | 5,68 |
| 105 (100 %) | 2,98 | 5,66 |

**Conclusion :** pas de plateau : chaque doublement fait gagner ~0,6 point. Même avec 11 batteries, le LightGBM bat la pente. La pente n'apprend presque rien des données. Message pour Daher : plus de batteries testées = meilleures prévisions, et la limite n'est pas atteinte ; le modèle final entraîné sur 131 batteries devrait faire un peu mieux que 2,98 (tendance, pas garantie).
**Question ouverte :** à nombre de batteries égal, vaut-il mieux des batteries de domaines variés ou d'un seul domaine ?
