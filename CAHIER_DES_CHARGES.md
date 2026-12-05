# Cahier des charges – Data Challenge IA PAU × Daher

> Prédiction de l'état de santé (SoH) futur de cellules de batterie
> Équipe : 3 personnes — voir aussi [GLOSSAIRE.md](GLOSSAIRE.md) pour les définitions.

---

## 1. Contexte

Daher (aéronautique) s'intéresse au vieillissement des batteries lithium-ion. Une batterie perd de la capacité avec l'usage (cycles) et le temps (âge), à une vitesse qui dépend de ses conditions d'utilisation (température, courant, état de charge…).

Aujourd'hui, la capacité réelle n'est connue que lors de **check-ups (CU)** ponctuels en laboratoire. Entre deux CU, et surtout **dans le futur**, on ne sait pas où en sera la batterie.

Les ingénieurs de Daher ont résumé des mesures BMS (tension, courant, température) en **27 caractéristiques par cycle équivalent (EFC)**, issues de plusieurs corpus (domaines) de données.

## 2. Finalité du projet

**Construire un modèle capable de prédire le SoH futur d'une cellule de batterie, à plusieurs horizons, à partir de son historique d'usage et de ses dernières mesures de capacité — et qui généralise à des cellules et des corpus qu'il n'a jamais vus.**

En pratique, pour Daher, cela sert à :
- anticiper la fin de vie d'une batterie (maintenance prédictive) ;
- réduire le besoin de tests de capacité coûteux ;
- comprendre quelles conditions d'usage accélèrent le vieillissement.

## 3. Énoncé technique du problème

| Élément | Description |
|---|---|
| **Entrée** | `history_df` : toutes les lignes (27 features) d'une cellule jusqu'à l'**origine** incluse ; `target_efc` : liste d'EFC futurs. |
| **Sortie** | Un tableau 1D : un SoH en % (ex. `87.3`) par EFC cible, dans le même ordre. |
| **Informations disponibles** | Le passé uniquement, dont le dernier SoH mesuré (`soh_last_cu`, `EFC_last_cu`). |
| **Interdit** | Utiliser `soh_pct`, `cell_id`, `domain_id`, `point_index` en entrée, ou toute information future. |
| **Métrique** | **MAE macro par cellule** (en points de %) — plus bas = mieux. |
| **Protocole serveur** | Une origine toutes les 8 lignes, cibles à +8, +16, +24… lignes jusqu'à la fin de la série. |

## 4. Données

- `train.parquet` : 148 218 lignes, 131 cellules, 3 domaines, aucune valeur manquante.
- Un domaine domine (115 cellules) ; les deux autres sont petits (6 et 10 cellules) et dans des conditions thermiques très différentes.
- Le test est **caché** sur le serveur (cellules inédites, potentiellement réparties différemment entre domaines).

## 5. Exigences

### 5.1 Exigences fonctionnelles

| ID | Exigence |
|---|---|
| F1 | Le modèle prédit un SoH fini (pas de NaN/inf) pour chaque EFC cible. |
| F2 | Le modèle n'utilise que l'information passée (causalité). |
| F3 | Le modèle fonctionne quel que soit l'horizon demandé (court comme très long). |
| F4 | Le modèle fonctionne pour des cellules de n'importe quel domaine, y compris inconnu. |
| F5 | Les résultats sont reproductibles (seed fixée, même entraînement → mêmes poids). |

### 5.2 Exigences techniques (contrat de soumission)

| ID | Exigence |
|---|---|
| T1 | Un dossier contenant à sa racine `submission.py` et `requirements.txt`, plus les fichiers de poids / modules auxiliaires. |
| T2 | `submission.py` expose `load_model()` (appelé une fois) et `predict(model, history_df, target_efc)`. |
| T3 | L'objet retourné par `load_model()` supporte `copy.deepcopy` ; l'état propre à une cellule est stocké dans le modèle, pas dans des variables globales. |
| T4 | Les fichiers sont chargés relativement à `Path(__file__).resolve().parent`. |
| T5 | `requirements.txt` : dépendances d'inférence uniquement, versions fixées, disponibles en wheels binaires. |
| T6 | Chaque étape (création d'environnement, installation, évaluation) tient en **moins d'1 h**. |
| T7 | La soumission passe localement `evaluate_submissions.py` sans erreur avant d'être envoyée. |
| T8 | Serveur cible : 2 GPU NVIDIA L40S, 31 cœurs CPU — le code doit aussi fonctionner sans GPU. |

## 6. Livrables

| # | Livrable | Échéance |
|---|---|---|
| L1 | Soumission n°1 (lien repo GitHub ou téléchargement) par mail à l'organisateur, objet « Soumission DC DAHER- NOM ÉQUIPE » | Samedi 20h |
| L2 | Soumission n°2 (modèle amélioré) | Dimanche 9h |
| L3 | Code final propre et documenté (scripts d'entraînement + soumission) | Dimanche 12h |
| L4 | Note de documentation : méthode, étapes d'entraînement, rôle des fichiers, résultats de validation, instructions d'exécution | Dimanche 12h |
| L5 | Soutenance orale (slides) | Dimanche 15h |
| L6 *(bonus)* | Analyse complémentaire (fréquence des CU, quantité de données, explicabilité…) | Dimanche 12h |
| L7 *(bonus)* | Interface visuelle : choisir une cellule + une origine → voir le SoH prédit aux différents horizons | Dimanche 15h |

## 7. Critères de réussite

1. **Score blind** : MAE macro inférieure aux références (persistance ≈ 11 pts, `mean_rate` ≈ 26,5 pts mesurés sur le train).
2. **Généralisation** : écart raisonnable entre le score par domaine et le score global en validation « un domaine laissé de côté ».
3. **Reproductibilité** : les résultats annoncés à l'oral sont retrouvés par les organisateurs.
4. **Clarté** : chaque membre de l'équipe sait expliquer la démarche complète.
5. **Pertinence métier** : on sait dire ce que le modèle apporte à Daher et ses limites.

## 8. Étapes du projet

### Étape 0 — Préparation *(tous)*
- Lire la documentation, le glossaire et les scripts fournis.
- Préparer et poser les questions aux organisateurs / Daher (voir § 11).
- Mettre en place l'environnement (Python, venv, Git, branches).
- **Fini quand** : chacun sait expliquer la tâche en 2 minutes et lance une baseline localement.

### Étape 1 — Exploration des données
- Courbes SoH vs EFC par cellule et par domaine.
- Fréquence des CU, distribution des horizons, comparaison des conditions (température, SoC, courant) entre domaines.
- Liens entre conditions d'usage et vitesse de dégradation.
- **Fini quand** : un notebook avec les graphiques clés et 5 à 10 constats écrits.

### Étape 2 — Protocole de validation *(à figer tôt, ne plus modifier ensuite)*
- Découpage par **cellules entières** (validation croisée par groupes).
- Validation « **un domaine laissé de côté** » pour mesurer la généralisation.
- Script qui fabrique un `test.parquet` de validation et réutilise `evaluate_future_soh.py`.
- **Fini quand** : une commande unique donne la MAE macro (globale + par domaine) de n'importe quelle soumission.

### Étape 3 — Références (baselines)
- Évaluer `mean_rate`, `gru_simple`, la persistance et une extrapolation simple de pente.
- **Fini quand** : un tableau des scores de référence sur notre validation.

### Étape 4 — Feature engineering
- Construire des variables pertinentes à l'origine : horizon, historique des CU, résumés des conditions d'usage récentes et cumulées…
- Vérifier systématiquement l'absence de fuite de données.
- **Fini quand** : un module de features réutilisable à l'entraînement **et** dans `submission.py`.

### Étape 5 — Modélisation et itérations
- Tester plusieurs familles de modèles, choisir la cible (SoH brut ou baisse depuis le dernier CU).
- Chaque essai est noté dans le tableau de suivi (idée → score validation).
- **Fini quand** : un modèle bat clairement les références sur toutes les validations.

### Étape 6 — Packaging et soumission
- Script d'entraînement qui produit les poids ; dossier de soumission autonome.
- Test complet avec `evaluate_submissions.py` (installation propre + évaluation + temps).
- **Fini quand** : soumission envoyée avant chaque créneau.

### Étape 7 — Analyses complémentaires *(bonus)*
- Ex. : effet de la fréquence des CU, effet de la quantité de données, importance des features.
- Pour chaque analyse : question, protocole, résultat, conclusion.

### Étape 8 — Documentation, soutenance, interface
- Note de documentation (L4), slides (L5), interface (L7).
- Répétition de l'oral : chacun présente une partie et peut répondre sur l'ensemble.

## 9. Organisation de l'équipe

| Rôle | Responsable | Missions principales |
|---|---|---|
| **A – Données & validation** | _à compléter_ | Étapes 1, 2, 3 ; analyse des erreurs ; analyses complémentaires (7). |
| **B – Modélisation** | _à compléter_ | Étapes 4, 5 ; choix du modèle final. |
| **C – Intégration & communication** | _à compléter_ | Squelette de soumission dès le début, étape 6, documentation, slides, interface (8). |

**Règles de fonctionnement**
- Le protocole de validation (étape 2) est **commun et figé** : tous les scores sont comparés avec lui.
- Un tableau de suivi partagé des expériences (date, auteur, idée, score global, score par domaine).
- Git : une branche par personne/fonctionnalité, `main` toujours fonctionnel.
- Point d'équipe de 10 min toutes les 2–3 h.
- Une soumission valide (même simple) le plus tôt possible : la sécurité avant la performance.

## 10. Planning indicatif

| Quand | Objectif |
|---|---|
| Avant le week-end | Étape 0, questions aux organisateurs, début étape 1. |
| Samedi matin | Étapes 1 → 3 terminées ; squelette de soumission fonctionnel. |
| Samedi après-midi | Étapes 4 → 5 ; premier modèle qui bat les références. |
| **Samedi 20h** | **Soumission n°1.** |
| Samedi soir | Améliorations, analyses complémentaires. |
| **Dimanche 9h** | **Soumission n°2.** |
| Dimanche matin | Nettoyage du code, documentation. |
| **Dimanche 12h** | **Rendu du code final + doc.** |
| Dimanche 12h–15h | Slides, interface, répétition. |
| **Dimanche 15h** | **Soutenance.** |

## 11. Questions ouvertes (à poser aux organisateurs / Daher)

1. Le test contient-il un domaine absent du train ? Mêmes proportions de domaines ?
2. Les cellules de test démarrent-elles en début de vie ? Un CU est-il toujours disponible dès la première ligne ?
3. Pondération de la note : score blind / code / doc / soutenance ? Le temps d'inférence compte-t-il ?
4. Environnement serveur : versions Python / CUDA / PyTorch, bibliothèques autorisées, accès internet pendant l'installation ?
5. Données externes (ex. dataset Nature 2024) ou modèles pré-entraînés autorisés ?
6. Que représentent les domaines ? Seuils de `hot` / `cold` / `high_soc` / `high_c_rate` ?
7. Capacité de référence du SoH : nominale ou mesurée au premier CU ?
8. Cas d'usage chez Daher : quel horizon compte le plus, quelle erreur est acceptable, intérêt pour l'incertitude / l'explicabilité ?

_Réponses obtenues :_
- …

## 12. Risques et parades

| Risque | Parade |
|---|---|
| Fuite de données (score local trop beau) | Validation par cellules entières, relecture croisée des features. |
| Mauvaise généralisation à un nouveau domaine | Validation « un domaine laissé de côté », modèles simples et robustes. |
| Soumission qui plante sur le serveur | Test avec `evaluate_submissions.py` en environnement propre, versions fixées, soumission précoce. |
| Perte de temps sur l'infrastructure (cloud) | Travailler en local, cloud seulement si besoin réel. |
| Équipe désynchronisée | Validation commune, tableau de suivi, points réguliers. |
| Oral fragile | Chacun maîtrise l'ensemble, répétition avant 15h. |
