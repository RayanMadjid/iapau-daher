# Data Challenge Daher 2026 — Prévoir l'état de santé (SoH) des batteries

Équipe CESI MAKERS : Kaouthar, Rayan, Louis — Data Challenge IA Pau × Daher, 4–6 décembre 2026.

**En une phrase :** un modèle LightGBM qui prédit la baisse de SoH d'une batterie depuis son dernier check-up, guidé par la physique du vieillissement et par les conseils des experts, validé par un protocole qui reproduit exactement le serveur.

| Résultat | MAE (points de SoH) |
|---|---|
| Baseline fournie (`mean_rate`), notre validation | 26,66 |
| Persistance (« rien ne change »), notre validation | 11,07 |
| **Soumission n°1 — serveur, 70 batteries inconnues** | **2,438** |
| Soumission n°2 — validation 5 plis (serveur : en attente) | 2,810 |

Ce README tient lieu de **note de soumission** : instructions (§2), étapes d'entraînement et rôle des fichiers (§3 et §4), méthode et résultats de validation (§5), limites (§6). Le détail de chaque expérience est dans [`JOURNAL.md`](JOURNAL.md).

---

## 1. Le problème

À chaque origine, le serveur donne l'historique d'une batterie (27 features par cycle) et demande son SoH à plusieurs EFC futurs, jusqu'à la fin de la série. Le score est la **MAE moyennée par batterie** : chaque batterie pèse autant, et les horizons longs dominent.

Trois conséquences ont guidé toute la conception :
- on prédit **la baisse depuis le dernier check-up (CU)**, seul moment où le SoH est vraiment mesuré ;
- l'horizon est compté **depuis ce CU** (`h_cu`) ;
- `soh_pct` est interpolé avec le CU suivant (donc avec le futur) : il sert de **cible**, jamais d'entrée.

---

## 2. Démarrage rapide

### Installation

Python 3.13 ou 3.14. Depuis la racine du dépôt :

```bash
python -m pip install pandas pyarrow lightgbm==4.7.0 scikit-learn scipy matplotlib
```

- Utiliser **`python -m pip`** (et non `pip` seul) : sous Windows, deux Python peuvent coexister.
- Sur Mac : `brew install libomp`, sinon `import lightgbm` échoue.
- Optionnel, pour la mesure d'énergie : `python -m pip install codecarbon`.

### Reproduire nos résultats

Toutes les commandes se lancent **depuis la racine du dépôt**.

| Étape | Commande | Résultat attendu | Durée |
|---|---|---|---|
| Baselines | `python exploration/02_baselines.py` | Persistance 11,07 ; `mean_rate` 26,66 | 1 min |
| Validation du modèle (5 plis) | `python exploration/04_lgbm.py` | MAE macro **2,810** | 15–20 min |
| Faux serveur (pli 0) | `python exploration/03_faux_serveur.py` | Crée `local_test/` | 10 s |
| Modèle de test, sans le pli 0 | `python exploration/05_entrainer_final.py --sans-pli-0` | `model.txt` de test | 2 min |
| Test avec le script officiel | `python evaluate_submissions.py --data-dir local_test --submissions mes_soumissions` | Statut `ok`, lgbm ≈ 3,37 | 2 min |
| **Modèle final (131 batteries)** | `python exploration/05_entrainer_final.py` | `model.txt` à 32 features | 2 min |

⚠️ Toujours relancer `05_entrainer_final.py` **sans option** après un test sur le faux serveur : sinon `model.txt` est le modèle de test, qui n'a pas vu le pli 0.
### Lancer la démo

```bash
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

Le modèle de la démo (`demo/model_sans_pli4.txt`) n'a pas vu les batteries du pli 4 : la prévision affichée est honnête. Si `features.py` change, il faut le ré-entraîner avec `python demo/entrainer_demo.py`, sinon la démo plante.

**En ligne** : déployée sur Streamlit Community Cloud (dépôt `RayanMadjid/iapau-daher`, branche `main`, fichier `demo/app.py`, Python 3.12). Le thème sombre vient de `.streamlit/config.toml`.

### Préparer l'envoi

```powershell
Remove-Item -Recurse -Force mes_soumissions\lgbm\__pycache__ -ErrorAction SilentlyContinue
Compress-Archive -Path mes_soumissions\lgbm\* -DestinationPath soumission_lgbm.zip -Force
```

Le zip doit contenir exactement `features.py`, `model.txt`, `requirements.txt` et `submission.py`, à la racine.

---

## 3. La soumission (`mes_soumissions/lgbm/`)

| Fichier | Rôle |
|---|---|
| `submission.py` | `load_model()` charge `model.txt` ; `predict()` calcule les features, prédit la baisse et renvoie `soh_cu − baisse` (baisse ≥ 0, jamais de `NaN`) |
| `features.py` | Calcul des features, **partagé par l'entraînement et la soumission** : un seul code, aucun décalage possible |
| `model.txt` | Le modèle LightGBM entraîné (400 arbres, 32 features, objectif L1) |
| `requirements.txt` | `numpy`, `pandas`, `lightgbm==4.7.0` (la version qui a écrit `model.txt`) |

### Les 32 features

| Groupe | Features | Ce qu'elles décrivent |
|---|---|---|
| État | `soh_cu`, `efc_cu`, `efc_origin`, `age_days`, `n_cu`, `days_per_efc` | Où en est la batterie |
| Vitesse | `slope_2`, `slope_4`, `slope_all` | Sa vitesse de perte sur ses CU passés (2 derniers, 4 derniers, tous) |
| Usage récent (32 cycles) | température, SoC, courant, repos, durée, tension | Son régime d'utilisation actuel |
| Stress cumulés par EFC | heures à SoC haut, au chaud, au froid, à fort courant | Ses « mauvais traitements » |
| Chimie (B6) | `soc_haut_est`, `soc_bas_est`, `stress_sei`, `stress_plating` | Combinaisons de stress tirées des mécanismes NMC/SiO (SEI, dépôt de lithium, silicium) |
| Experts (B11, B12) | `r_hausse`, `r_tendance`, `charge_froid_recent`, `charge_froid_cumul` | Résistance interne approchée, **relative au début de vie** ; charge faite au froid |
| Horizon | `h_cu`, `h_origin`, `drop_lin2` | La question posée, et la baisse que donnerait la vitesse récente |

### L'entraînement (`exploration/04_lgbm.py`)

- **Exemples** : une origine toutes les 8 lignes de chaque batterie, des cibles toutes les 8 lignes jusqu'à la fin, comme le serveur (~2,1 millions de paires sur les 131 batteries).
- **Cible** : la baisse de SoH depuis le dernier CU.
- **Poids** : 1 / (nombre de paires de la batterie), pour que chaque batterie pèse autant, comme dans le score.
- **LightGBM** : 400 arbres, `learning_rate` 0,05, `num_leaves` 31, `min_child_samples` 200, objectif L1 (la MAE du score).

---

## 4. Structure du dépôt

| Chemin | Contenu |
|---|---|
| `exploration/validation.py` | **Le thermomètre commun** : 5 plis par batterie, stratifiés par domaine ; score identique au script officiel (vérifié : 11,391 des deux côtés sur le pli 0) |
| `exploration/folds.csv` | Le découpage figé des 131 batteries — à ne jamais modifier |
| `exploration/banc.py` | Banc d'essai double : précision (5 plis) + transfert (chaque domaine exclu à tour de rôle) |
| `exploration/01` à `05` | La chaîne principale : découverte, baselines, faux serveur, modèle, entraînement final |
| `exploration/06_b` à `18_b`, `40_b` à `45_b` | Expériences d'amélioration du modèle (Rayan) |
| `exploration/13_k`, `46_k` à `49_k` | Contrôle qualité des données et expériences physiques (Kaouthar) |
| `exploration/20_c` à `34_c` | Analyses : importance, horizon, transfert, efficacité en données, genou, RUL, résistance, démo (Louis) |
| `exploration/figures/` | Graphiques et tableaux produits par les analyses, dont `demo_batterie.html` (démo de l'oral) |
| `exploration/soumission_pente/` | Soumission de secours « pente par batterie » |
| `mes_soumissions/lgbm/` | **La soumission** |
| `mes_soumissions/persistance/` | Soumission de secours « persistance » |
| `JOURNAL.md` | Chaque expérience : question, hypothèse écrite avant, observation, conclusion |
| `submissions/`, `train_*.py`, `evaluate_*.py`, `schema.json` | Fichiers fournis par les organisateurs |
| `demo/` | Démo live Streamlit de l'oral : une batterie jamais vue (pli 4), prévue check-up par check-up avec le `predict()` de la soumission n°2 (Rayan) |
| `roadmap.md` | Les étapes du projet expliquées pas à pas : ce que fait chaque script, pourquoi, ce qu'on en a conclu |
| `CAHIER_DES_CHARGES.md`, `GLOSSAIRE.md` | Le cahier des charges de l'équipe et les définitions (SoH, EFC, CU…) |

---

## 5. La démarche

Chaque expérience suit la même boucle, consignée dans `JOURNAL.md` : **question → hypothèse écrite avant → expérience → observation → conclusion**. Les échecs y sont aussi.

Les règles qui ont guidé les décisions :

1. **Un thermomètre unique** : `validation.py` et `folds.csv`, vérifiés identiques au serveur.
2. **Une idée par expérience**, comparée à la référence sur les 5 plis.
3. **Le bruit est mesuré** : changer la graine fait varier le score de 0,024 (B9). Un gain inférieur à 0,03 n'est pas une preuve ; on le confirme sur plusieurs graines.
4. **Précision et transfert** : une version n'est gardée que si elle gagne sur les 5 plis **et** ne se dégrade pas sur les domaines exclus.
5. **Pas de fuite** : seul ce qui était mesuré avant l'origine sert d'entrée.


### Ce qu'on a gardé, ce qu'on a rejeté, et pourquoi

Critère commun : une idée est gardée si elle fait baisser l'erreur sur les 5 plis au-delà du bruit (0,03), sans dégrader le transfert vers un domaine jamais vu. Le détail de chaque expérience est dans `JOURNAL.md`.

#### Gardé

| Élément | Chiffre | Pourquoi |
|---|---|---|
| Validation 5 plis par batterie, stratifiée par domaine | Identique au serveur (11,391 des deux côtés) | Le thermomètre fiable sur lequel reposent toutes les décisions |
| LightGBM | 2,984 dès la v1 | Meilleur que toutes les alternatives mesurées, rapide, sobre, explicable |
| Cible = baisse depuis le dernier CU, poids égal par batterie, objectif L1 | — | Aligné sur la façon dont le serveur note |
| B6 : features chimie (fenêtre de SoC, chaleur × SoC élevé, froid × courant) | 2,984 → 2,911 | Chaque graine bat chaque graine de la référence ; gain de 3 fois le bruit, surtout sur ddb3 |
| B3 : une origine toutes les 8 lignes | Seul 2,941 ; avec B6 **2,838** | Gain modeste seul, gardé parce qu'il s'additionne très bien à B6 |
| B11 : résistance relative au début de vie, B12 : charge au froid | 2,838 → **2,810** | Gains réguliers ensemble (chaque graine bat la référence), transfert non dégradé (6,66 contre 6,73) |
| Toutes les lignes de données | < 1,2 % de lignes particulières | Toutes expliquées ; le serveur contient les mêmes cas |

#### Rejeté

| Élément | Chiffre | Pourquoi |
|---|---|---|
| `mean_rate` (baseline fournie) | 26,66 | Même vitesse pour toutes les batteries, alors que les vitesses varient d'un facteur 60 |
| Persistance | 11,07 | Ne prévoit jamais de baisse ; gardée comme soumission de secours |
| Pente par batterie | 5,66 | LightGBM fait 2 fois mieux ; gardée comme secours |
| GRU fourni | 4,59 | Trop peu de données pour un réseau de neurones ; s'effondre sur un domaine jamais vu (5,93) |
| Mélange GRU + pente | 4,62 | Pas mieux que le GRU seul |
| B1 : accélération | 2,978 | Dans le bruit, et dégrade B6 combiné (2,937 contre 2,911) |
| B2 : monotonie | 2,986 | Aucun effet : les baisses prédites étaient déjà monotones |
| B4 : 800 arbres | 3,011 | Les réglages étaient déjà bons ; le gain devait venir des features |
| B5 : fenêtre de 64 cycles | 2,979 | Dans le bruit ; les petits domaines se dégradent |
| B7 : donner le domaine au modèle | 2,988 | Aucun gain, et impossible sur le serveur. Résultat précieux : le modèle s'appuie sur des mécanismes, pas sur l'identité de la cellule |
| B15 : courbe physique √EFC + EFC | 2,812 | Aucun gain ; transfert dégradé (paramètres dépendants de la chimie) |
| B16 : tension à SoC égal | 2,822 | Aucun gain ; transfert dégradé (signal noyé dans des résumés qui mélangent charge et décharge) |
| B17 : apprendre la vitesse de baisse (× horizon) | 3,078 | Forcer l'extrapolation amplifie les erreurs aux longs horizons ; transfert effondré (9,25). L'absence d'extrapolation des arbres est un garde-fou |
| Résistance en ohms (valeur absolue) | — | Dépend de la taille de la cellule ; remplacée par une valeur relative |
| Supprimer les lignes « anormales » | — | Expliquées, et le modèle doit rester robuste aux mêmes cas sur le serveur |

**La leçon principale :** les domaines ont des chimies différentes (NMC ou NCA, confirmé par les organisateurs). Ce qui se transfère d'une chimie à l'autre, ce sont les grandeurs **relatives à la batterie elle-même** (vitesses mesurées, résistance rapportée au début de vie) ; les grandeurs **calibrées sur des constantes** (seuils chimie, paramètres de courbe) se transfèrent mal.

### Qualité des données

11 règles de cohérence vérifiées (`13_k_controle_qualite.py`) : moins de 1,2 % de lignes particulières (repos de 30 h, intervalles partiels, CU daté légèrement après la fin du cycle), toutes expliquées et **conservées**, pour que le modèle reste robuste aux mêmes cas sur de nouvelles données.

### Sobriété

Entraînement complet sur CPU en environ 2 minutes, ≈ 0,6 Wh (mesure `codecarbon`, ordre de grandeur) ; prédiction du serveur en 43 s pour plus d'un million de paires. Aucun GPU, aucun cloud.

---

## 6. Limites

- Seulement **3 domaines**, dont 2 très petits (6 et 10 batteries) : le transfert vers une nouvelle chimie reste incertain.
- Certaines constantes physiques sont des **ordres de grandeur** (énergie d'activation de 50 kJ/mol), pas des valeurs mesurées sur nos cellules.
- La résistance interne est **approchée** (`v_std / i_std`) : elle suit l'usure mais n'annonce pas le genou. Des mesures d'impédance réelles (disponibles dans le jeu du KIT) permettraient d'aller plus loin.
- Le modèle ne donne **pas d'intervalle d'incertitude**, alors que c'est ce qu'attend un usage aéronautique.

---

## 7. Remerciements

Merci à Raphaël Le Lain, Mathilde Motard et Paul Gay pour leurs réponses sur la chimie, la résistance interne et l'impédance, qui ont directement inspiré les features B6, B11 et B12.
