# Glossaire du challenge Daher – Prédiction du SoH

Tous les termes à connaître pour comprendre le sujet, les données, l'évaluation et le vocabulaire ML utilisé dans l'équipe.

---

## 1. Batteries : les notions physiques

| Terme | Définition |
|---|---|
| **Cellule** | Une batterie élémentaire (un « élément »). Une batterie complète (pack) est un assemblage de cellules. Dans le challenge, chaque `cell_id` est une cellule suivie pendant toute sa vie. |
| **Li-ion NMC/C-SiO** | Chimie des cellules du dataset public cité : cathode Nickel-Manganèse-Cobalt, anode graphite + silicium. La chimie influence fortement la vitesse de vieillissement. |
| **Capacité** | Quantité de charge qu'une cellule peut stocker, en **ampères-heures (Ah)**. 3 Ah = la cellule peut fournir 3 A pendant 1 h. Elle diminue avec le vieillissement. |
| **Capacité de référence / nominale** | La capacité « neuve » qui sert de base au calcul du SoH. |
| **SoH (State of Health)** | État de santé = capacité actuelle / capacité de référence, en **%**. Neuve ≈ 100 %. On considère souvent qu'une cellule est en **fin de vie** vers 70–80 % (selon l'usage). **C'est ce qu'on prédit.** |
| **SoC (State of Charge)** | État de charge = niveau de « remplissage » à un instant donné (comme la jauge d'un téléphone). Dans les données : fraction, 0,8 = 80 %. À ne pas confondre avec le SoH. |
| **EFC (Equivalent Full Cycle)** | Cycle complet équivalent : mesure l'usage cumulé. 1 EFC = avoir fait passer l'équivalent d'une charge + décharge complète, même en plusieurs petits morceaux (ex. 2 demi-cycles = 1 EFC). **C'est l'axe « temps d'usage » du challenge.** |
| **Âge calendaire** | Temps écoulé en jours (`age_days`), que la cellule soit utilisée ou non. |
| **Vieillissement en cyclage** | Dégradation due à l'usage (charges/décharges). Lié à l'EFC. |
| **Vieillissement calendaire** | Dégradation due au temps qui passe, même au repos. Accéléré par la chaleur et un SoC élevé. Lié à `age_days`, `high_soc_hours_cumulative`, `hot_hours_cumulative`. |
| **Tension (V)** | « Pression » électrique aux bornes, en volts. Varie avec le SoC (≈ 3 V vide, ≈ 4,2 V pleine pour du Li-ion). |
| **Courant / Intensité (A)** | Débit de charge, en ampères. Positif/négatif selon charge ou décharge. |
| **C-rate** | Courant rapporté à la capacité. 1C = courant qui vide la cellule en 1 h ; 2C = en 30 min. Un C-rate élevé fatigue davantage la cellule. |
| **Valeur efficace (RMS)** | `i_rms` : mesure de l'« intensité moyenne d'effort » du courant, indépendamment du signe. Plus représentatif de l'échauffement que la moyenne. |
| **Température** | Facteur majeur du vieillissement : chaud = réactions parasites accélérées ; froid + fort courant = risque de dépôt de lithium (*lithium plating*). |
| **Repos (rest)** | Période sans courant. `rest_fraction` = part du temps au repos. |
| **Impédance / résistance interne** | Résistance « interne » de la cellule ; elle augmente avec l'âge. Pas fournie directement ici, mais citée dans l'article source. |
| **Knee point (genou)** | Point où la dégradation **accélère** brutalement après une phase quasi linéaire. Rend les extrapolations linéaires dangereuses sur les longs horizons. |
| **BMS (Battery Management System)** | Électronique qui surveille la batterie (tension, courant, température) — c'est la source des mesures brutes. |
| **CU (Check-Up)** | Test périodique en laboratoire qui **mesure réellement la capacité**. C'est le **seul moment où le SoH est connu** pour de vrai. Entre deux CU, il est inconnu. |

---

## 2. Les données (`train.parquet`)

Chaque **ligne** = un résumé d'environ **1 EFC** de la vie d'une cellule.

### Métadonnées (non fournies au modèle sur le serveur)

| Colonne | Signification |
|---|---|
| `cell_id` | Identifiant (anonymisé) de la cellule. |
| `domain_id` | Corpus/source d'origine des données. 3 domaines dans le train (un très majoritaire : 115 cellules sur 131). Utile pour tester la généralisation. |
| `point_index` | Ordre chronologique de la ligne dans la série. Peut avoir des sauts (lignes retirées). |
| `soh_pct` | **La cible** : SoH interpolé par PCHIP, en %. **Jamais disponible à l'inférence.** |

### Les 27 caractéristiques (features)

| Colonne | Signification |
|---|---|
| `EFC` | Usage cumulé à la fin du résumé. |
| `age_days` | Âge calendaire cumulé (jours). |
| `delta_EFC` | EFC ajoutés pendant ce résumé (≈ 1, parfois partiel). |
| `duration_hours` | Durée réelle du résumé (h). |
| `v_mean`, `v_std` | Moyenne / écart-type de la tension. |
| `i_mean`, `i_std`, `i_rms` | Moyenne / écart-type / valeur efficace du courant. |
| `t_mean`, `t_min`, `t_max`, `t_delta` | Température moyenne, min, max, variation (°C). |
| `soc_mean`, `soc_std`, `soc_delta` | État de charge moyen, écart-type, variation (fraction). |
| `rest_fraction` | Part du temps au repos. |
| `charge_Ah`, `discharge_Ah` | Charge entrée / sortie pendant le résumé (Ah). |
| `max_rest_hours` | Plus longue période de repos (h). |
| `high_soc_hours_cumulative` | Heures cumulées à SoC élevé depuis le début de vie. |
| `hot_hours_cumulative`, `cold_hours_cumulative` | Heures cumulées au chaud / au froid. |
| `high_c_rate_hours_cumulative` | Heures cumulées à fort courant. |
| `has_cu` | Un CU est disponible à la fin de ce résumé (vrai pour toutes les lignes du train). |
| `soh_last_cu` | SoH mesuré au **dernier CU passé** (%). Information **légale** à utiliser. |
| `EFC_last_cu` | EFC auquel ce dernier CU a été fait. |

> Les colonnes `*_cumulative` résument tout le passé : elles sont précieuses pour décrire « comment la cellule a été traitée ».

---

## 3. Le challenge et l'évaluation

| Terme | Définition |
|---|---|
| **Prévision (forecast)** | Prédire une valeur future à partir du passé. |
| **Origine** | Le « maintenant » de la prévision : la dernière ligne de l'historique fourni au modèle. |
| **Historique (`history_df`)** | Toutes les lignes de la cellule jusqu'à l'origine incluse (27 features). |
| **Cible (`target_efc`)** | Les EFC futurs auxquels on doit prédire le SoH. |
| **Horizon** | Distance entre la cible et l'origine : `EFC_cible − EFC_origine`. Plus il est long, plus c'est dur. |
| **Multi-horizon** | On prédit plusieurs horizons à la fois depuis une même origine. |
| **Stride (pas)** | Le serveur prend une origine toutes les **8 lignes** et des cibles à +8, +16, +24… lignes. |
| **PCHIP** | *Piecewise Cubic Hermite Interpolating Polynomial* : interpolation lisse entre les CU qui ne crée pas d'oscillations. Sert à fabriquer `soh_pct` entre deux mesures réelles. |
| **Causalité / données causales** | Un modèle causal n'utilise **que le passé**. `soh_pct` utilise le CU suivant (futur) → interdit en entrée. |
| **MAE (Mean Absolute Error)** | Erreur absolue moyenne : moyenne de \|prédit − réel\|. En **points de %** ici. Plus bas = mieux. |
| **MAE macro cellule** | On calcule une MAE **par cellule**, puis on fait la moyenne des cellules → chaque cellule pèse autant, qu'elle ait 100 ou 5 000 paires. (Opposé : MAE *micro* = toutes les paires mélangées, dominée par les longues cellules.) |
| **Paire (origine, cible)** | Une prédiction évaluée. |
| **Évaluation blind** | Le test est caché sur le serveur : on ne voit ni les données ni les cibles, seulement le score renvoyé. |
| **`submission.py`** | Fichier à rendre, avec `load_model()` (appelé une fois) et `predict(model, history_df, target_efc)` (retourne un SoH par cible). |
| **`requirements.txt`** | Liste des dépendances Python pour l'inférence (une par ligne, avec version). |
| **Worker** | Processus séparé qui charge votre soumission et répond aux requêtes de l'évaluateur. |
| **`deepcopy`** | Copie complète d'un objet Python. Le worker copie votre modèle au début de chaque cellule → l'objet doit être copiable. |
| **Inférence** | Utiliser un modèle déjà entraîné pour prédire (≠ entraînement). Le serveur ne fait **que** de l'inférence. |
| **Temps d'inférence** | Temps cumulé des appels à `predict` ; mesuré et classé aussi. |
| **Baseline** | Modèle de référence simple, à battre. Fournies : `mean_rate` (taux moyen de baisse) et `gru_simple` (petit réseau GRU). |
| **Persistance** | Baseline naïve : « le SoH futur = le dernier SoH mesuré ». Étonnamment difficile à battre de beaucoup. |

---

## 4. Vocabulaire machine learning utile

| Terme | Définition |
|---|---|
| **Feature / caractéristique** | Une variable d'entrée du modèle. |
| **Feature engineering** | Créer de nouvelles features à partir des données (ex. pente entre les deux derniers CU, horizon, moyenne de température sur les 50 derniers EFC). |
| **Target / cible** | Ce qu'on prédit. Astuce fréquente : prédire la **baisse** `soh_last_cu − soh_futur` plutôt que le SoH brut. |
| **Train / validation / test** | Train = apprendre ; validation = choisir entre modèles/réglages ; test = score final (ici sur le serveur). |
| **Validation par groupes (GroupKFold)** | Découper par **cellules entières** (jamais une même cellule dans train et validation), sinon le score est artificiellement bon. |
| **Leave-one-domain-out** | Entraîner sur 2 domaines, valider sur le 3e → mesure la capacité à généraliser à un corpus inconnu. |
| **Fuite de données (data leakage)** | Quand une information indisponible en conditions réelles (futur, cible) se glisse dans l'entraînement → score trop beau, effondrement au test. |
| **Sur-apprentissage (overfitting)** | Le modèle apprend par cœur le train et généralise mal. Risque élevé avec seulement 131 cellules. |
| **Domain shift** | Les données de test diffèrent des données d'entraînement (autre corpus, autres conditions). |
| **Hyperparamètres** | Réglages du modèle choisis par l'humain (profondeur d'arbre, taux d'apprentissage…). |
| **Normalisation** | Mettre les features à une échelle comparable (ex. soustraire la médiane, diviser par l'écart-type). Indispensable pour les réseaux de neurones. |
| **Gradient boosting (LightGBM, XGBoost)** | Modèles à base d'arbres de décision, très performants sur données tabulaires, rapides à entraîner. |
| **RNN / GRU / LSTM** | Réseaux de neurones pour séquences : lisent l'historique pas à pas. La baseline utilise un GRU. |
| **Seed (graine)** | Nombre fixant l'aléatoire → résultats reproductibles. Important : les organisateurs vérifient la reproductibilité. |
| **Explicabilité (ex. SHAP)** | Comprendre pourquoi le modèle prédit ce qu'il prédit (quelles features comptent). Bonus apprécié à l'oral. |
| **Incertitude / intervalle de prédiction** | Donner une fourchette (ex. 82 % ± 3) plutôt qu'une valeur seule. Utile côté métier. |
