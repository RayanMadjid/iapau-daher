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

## C1 — Importance des features et erreur selon l'horizon (Louis, sam. vers 15 h)

**Ce qu'on fait :** `20_c_importance_horizon.py` : LightGBM (recette `04_lgbm.py`) entraîné sur les plis 1 à 4, analysé sur le pli 0. Part de chaque feature dans le gain des arbres, puis erreur par tranche d'horizon (moyenne par batterie, puis par tranche), comparée à la persistance. Figures : `figures/importance_features.png`, `figures/erreur_par_horizon.png`.
**Pourquoi :** explicabilité pour les équipes métier, et « portée de prévision fiable » pour un avionneur.
**Hypothèse (écrite avant) :** les vitesses passées (`slope_*`, `drop_lin2`) et l'horizon dominent, l'usage pèse peu ; l'erreur dépasse 5 points au-delà de ~400 EFC.
**Observation :** part du gain par famille : tendance passée 34,5 % (`drop_lin2` seul 25,7 %), usage 33,3 % (`soc_std` 4,6, `soc_mean` 4,1, froid 3,6, `t_mean` 3,5…), horizon 18,5 % (`h_cu` 12,0), état au dernier CU 13,6 %.

| Horizon (EFC) | 0–50 | 50–100 | 100–200 | 200–400 | 400–800 | > 800 |
|---|---|---|---|---|---|---|
| LightGBM | 1,37 | 2,25 | 3,38 | 4,66 | 4,83 | 7,20 |
| Persistance | 3,94 | 6,25 | 9,04 | 12,57 | 15,79 | 22,60 |
| Part des paires | 5 % | 5 % | 9 % | 16 % | 22 % | 43 % |

**Conclusion :** hypothèse en partie fausse. La tendance passée domine bien, mais l'usage pèse autant (un tiers), et ce sont les conditions que C3 relie au vieillissement (froid, SoC) : le modèle a appris quelque chose de physique. L'erreur reste sous 5 points jusqu'à 800 EFC, puis monte à 7,2 : **portée de prévision fiable ≈ 800 EFC**. Le LightGBM divise l'erreur de la persistance par environ 3 à tous les horizons. Les horizons > 800 EFC font 43 % des paires : c'est là qu'il reste le plus à gagner. Précaution : l'importance par gain dit ce que le modèle utilise, pas ce qui cause le vieillissement ; des features corrélées (froid, `t_mean`) se partagent le gain.
**Question ouverte :** que se passe-t-il au-delà de 800 EFC : genou mal anticipé ? (piste pour B : features de courbure, monotonie)

## C3 — Conditions d'usage et vitesse de vieillissement (Louis, sam. vers 15 h)

**Ce qu'on fait :** `22_c_conditions.py` : une ligne par batterie (perte moyenne de SoH par EFC, conditions moyennes), corrélation de Spearman avec la perte, sur toutes les batteries puis dans 4f3c seul. Tableau : `figures/conditions_par_batterie.csv`, figure : `figures/conditions_vs_vitesse.png`.
**Pourquoi :** relier le modèle à la physique (SEI : chaud et SoC haut ; dépôt de lithium : froid et fort courant).
**Hypothèse (écrite avant) :** chaleur, SoC haut et fort courant vont avec une perte rapide.
**Observation :** Spearman avec la perte par EFC (toutes | 4f3c seul) : froid +0,50 | +0,50 ; température moyenne −0,49 | −0,44 ; SoC moyen +0,46 | +0,56 ; heures à SoC haut +0,43 | +0,41 ; heures chaudes −0,41 | −0,41 ; part de repos +0,39 | +0,53 ; fort courant +0,16 | +0,23 ; i_rms +0,09 | +0,17. Les liens tiennent dans 4f3c seul : ce n'est pas un effet de domaine. 4f3c est testé à 5 paliers de température (≈ 0, 10, 20, 30, 40 °C). Température et SoC sont quasi indépendants (+0,13 dans 4f3c) : deux effets séparés.
**Conclusion :** hypothèse en partie fausse. Le SoC haut accélère bien le vieillissement (cohérent avec la SEI), mais c'est le **froid**, pas le chaud, qui va avec une perte rapide (cohérent avec le dépôt de lithium). Le courant pèse peu. La part de repos accélère la perte par EFC : une batterie qui se repose vieillit aussi au calendrier, et la perte compte par cycle (lien en partie dû au froid : +0,46 entre repos et froid). Précaution pour l'oral : corrélation n'est pas cause, et les conditions ont été choisies par les expérimentateurs.
**Question ouverte :** C1 montre que le LightGBM s'en sert déjà (un tiers du gain pour l'usage). Reste à savoir si ces features physiques l'aident en domaine jamais vu, ou si elles l'y gênent (piste pour B : retirer l'usage et refaire C2).

## C5 — Durée de vie restante : quand passe-t-on sous 80 % ? (Louis, sam. vers 15 h 30)

**Ce qu'on fait :** `30_c_rul.py` : sur les 5 plis communs, pour chaque batterie de test qui passe sous 80 % (126 sur 131) et chaque origine où le dernier CU est encore au-dessus de 80 %, on prédit le SoH sur une grille d'EFC futurs et on lit le premier passage sous 80 %. Erreur = EFC prédit − EFC réel du passage. LightGBM (recette `04_lgbm.py`) comparé à la pente.
**Pourquoi :** c'est la question d'un avionneur : quand remplacer la batterie ? Le score officiel ne la mesure pas directement.
**Hypothèse (écrite avant) :** l'erreur sur la date grandit avec la vie restante ; quand il reste moins de 200 EFC, le LightGBM se trompe de moins de 50 EFC, et fait mieux que la pente.
**Observation :** 126 batteries, 10 340 origines. Erreur sur la date du passage à 80 % (médiane des batteries, en EFC) :

| Vie restante réelle | < 100 | 100–200 | 200–400 | 400–800 | > 800 |
|---|---|---|---|---|---|
| LightGBM | 25 | 51 | 80 | 125 | 253 |
| Pente | 43 | 114 | 235 | 363 | 466 |
| Biais LightGBM (+ = annonce trop tard) | +8 | +15 | −1 | −44 | −167 |
| Biais pente | +16 | +60 | +111 | +215 | +209 |
| LightGBM en retard de plus de 50 EFC | 17 % | 32 % | 29 % | 27 % | 18 % |

**Conclusion :** hypothèse presque confirmée : l'erreur grandit avec l'échéance, le LightGBM fait 2 à 3 fois mieux que la pente, et se trompe de 25 EFC quand il reste moins de 100 EFC (51 entre 100 et 200, un peu au-dessus des 50 prévus). En relatif, l'erreur tombe à environ 20–30 % de la vie restante dès 200 EFC. Point clé pour un avionneur : loin de l'échéance, le LightGBM annonce la fin de vie **trop tôt** (prudent) ; la pente l'annonce **trop tard** (dangereux), à cause de son amortissement. Près de l'échéance, le LightGBM est légèrement en retard (+8 à +15 EFC) : il faudrait une marge de sécurité. Limite : 110 batteries sur 126 viennent de 4f3c.
**Marge de sécurité (calcul complémentaire) :** pour que 95 % des alertes n'arrivent pas trop tard, il faut ne retenir qu'une fraction de la vie restante prédite : 0,36 quand le modèle prédit moins de 200 EFC, 0,41 entre 200 et 400, 0,51–0,55 au-delà (0,44 toutes origines confondues). Le prix : en médiane, on remplacerait la batterie avec 58 % de sa vie utile restante encore disponible.
**Question ouverte :** cette marge est large parce que quelques batteries s'effondrent brutalement (genou, C6) ; un modèle qui anticipe le genou la réduirait (piste pour B).

## C6 — Le genou de vieillissement (Louis, sam. vers 15 h 30)

**Ce qu'on fait :** `31_c_genou.py` : pour chaque batterie avec au moins 6 CU, ajustement d'une courbe en deux droites raccordées sur les points de CU ; genou si la perte au moins double après la cassure (3 CU minimum de chaque côté). Méthode maison, sans code externe. Puis croisement de l'EFC du genou avec les conditions de C3. Figure : `figures/genou.png`, tableau : `figures/genou_par_batterie.csv`.
**Pourquoi :** le genou est ce qui rend les prévisions lointaines difficiles (C1 : erreur 7,2 au-delà de 800 EFC) ; savoir quand il arrive intéresse directement Daher.
**Hypothèse (écrite avant) :** la majorité des batteries suivies assez longtemps ont un genou ; il arrive plus tôt au froid et à SoC haut, les mêmes conditions que la perte rapide (C3).
**Observation :** premier essai faussé : la cassure tombait sur la chute rapide du rodage (52 batteries sur 92 « ralentissaient »). On écarte donc les CU avant 10 % de la durée suivie et on ne garde que les cassures qui accélèrent. Résultat : 59 batteries avec au moins 6 CU, genou net chez 47 (80 %) ; après le genou la perte va 6 fois plus vite (médiane). SoH au genou : 74,8 % en médiane (quartiles 72,8–81,3). EFC du genou : 4f3c 1083, 8ee9 609, ddb3 591 (médianes ; 8ee9 et ddb3 n'ont que 4 et 1 batteries). Spearman avec l'EFC du genou : heures à SoC haut par EFC −0,51 (p < 0,001), jours par EFC −0,38 (p = 0,009), température +0,06 et froid −0,06 (aucun lien).
**Conclusion :** hypothèse en partie fausse. Le genou est fréquent, et le temps passé à **SoC haut** l'avance nettement. Mais le **froid**, qui accélère la perte moyenne (C3), n'avance pas le genou : deux mécanismes différents. Le genou arrive le plus souvent **après** le seuil de 80 % : la fin de vie usuelle tombe encore dans la phase régulière, plus facile à prévoir. Les erreurs au-delà de 800 EFC (C1) viennent en partie des genoux. Limites : 47 batteries, presque toutes de 4f3c ; seuils (×2, 10 % de rodage) choisis à la main.
**Question ouverte :** une feature « heures à SoC haut cumulées » plus directe aiderait-elle le LightGBM à anticiper le genou ? (piste pour B)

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

## C7 — Démo de l'oral : une batterie jamais vue, prédite au fil de sa vie (Louis, sam. vers 16 h)

**Ce qu'on fait :** `32_c_demo.py` : une batterie de test (cell_0e8dfbdc073358fd, 4f3c), modèle entraîné sur les 4 autres plis. Pour 9 origines de sa naissance au passage sous 80 %, prévision de la courbe de SoH (LightGBM et pente) et date prévue du passage. Sortie : `figures/demo_batterie.json`, qui alimente la démo animée du deck.
**Pourquoi :** montrer concrètement, sur une batterie, ce que résume le tableau de C5 ; c'est plus parlant qu'une moyenne pour le jury.
**Hypothèse (écrite avant) :** pas d'hypothèse à tester, c'est une illustration. Précaution prise avant de lancer : choisir une batterie **représentative**, pas la meilleure. Son erreur médiane sur la date (56 EFC LightGBM, 210 pente, d'après `rul_par_origine.csv`) est proche de la médiane de toutes les batteries (52 et 190).
**Observation :** passage réel sous 80 % à 868 EFC. Avec un seul CU, le LightGBM annonce 162 EFC (706 trop tôt). Ensuite il reste à 14–94 EFC de la vraie date. La pente démarre 275 EFC trop tôt puis l'annonce jusqu'à 234 EFC trop tard.
**Conclusion :** la batterie illustre bien C5 : prévision serrée dès quelques CU, pente en retard. À dire à l'oral : c'est une batterie parmi 126, choisie pour être typique.
**Pour l'oral :** la démo est confiée à Kaouthar (son fil : démo et poursuite du projet). Page autonome `figures/demo_batterie.html`, à ouvrir dans un navigateur, sans réseau : ← → pour changer d'étape, espace pour pause ou lecture. `python exploration/32_c_demo.py --page` la refait sans réentraîner.

## C8 — Chiffres « leviers d'usage » de l'oral (Louis, sam. vers 16 h)

**Ce qu'on fait :** `33_c_chiffres_oral.py`, à partir des tableaux de C3 et C6, sans entraînement. Deux calculs :
- vitesse de perte médiane du tiers le moins exposé et du tiers le plus exposé, pour chaque condition d'usage ;
- EFC médian du genou selon que la batterie est peu ou très exposée au SoC haut, avec une coupure à la médiane.

**Pourquoi :** un coefficient de Spearman ne parle pas à Daher, alors qu'un « ×2,5 » si.
**Hypothèse :** non écrite avant, calcul fait directement pour traduire C3 et C6 ; on attendait les mêmes signes que les corrélations.
**Observation :** perte en points de SoH pour 100 EFC, du tiers le moins exposé au tiers le plus exposé :

| Condition | Tiers bas | Tiers haut | Rapport |
|---|---|---|---|
| SoC haut | 2,2 | 5,5 | ×2,5 |
| Froid | 2,8 | 8,1 | ×2,9 |
| Repos | 2,9 | 6,0 | ×2,1 |
| Température moyenne | 5,1 | 2,6 | ÷2 |

Pour le genou, les batteries peu exposées au SoC haut l'atteignent vers 1 150 EFC, les très exposées vers 660 EFC (24 et 23 batteries).
**Conclusion :** même message que C3 et C6, en ordres de grandeur utilisables. Ce sont des corrélations : le repos est lié au froid (0,46), et une batterie « chaude » est surtout une batterie qui n'a pas froid.

## C3 bis — Lecture chimie : à température comparable, les domaines vieillissent-ils pareil ? (Louis, sam. vers 16 h 30)

**Ce qu'on fait :** fin de `22_c_conditions.py` : on classe les batteries par température moyenne (froid < 15 °C, tempéré 15–30, chaud 30–45, très chaud > 45) et on compare la perte médiane par EFC des domaines dans chaque classe, avec le nombre de batteries par case.
**Pourquoi :** axe chimie. Si deux domaines vieillissent à des vitesses différentes dans les mêmes conditions, la différence vient de la cellule (chimie, fabrication) ou du protocole, pas de l'usage.
**Hypothèse (écrite avant) :** on sait déjà que ddb3 est testé très chaud (48 °C en médiane) et 8ee9 vers 18 °C. Les cases communes seront donc presque vides : une seule case vraiment comparable, « tempéré », entre 4f3c et 8ee9. 8ee9 y perdrait plus vite que 4f3c, puisque son genou arrive plus tôt (C6).
**Observation :** perte médiane par EFC, avec le nombre de batteries entre parenthèses.

| Classe de température | 4f3c | 8ee9 | ddb3 |
|---|---|---|---|
| Froid | 0,068 (60) | — | 0,039 (3) |
| Tempéré | 0,026 (30) | 0,055 (5) | — |
| Chaud | 0,025 (25) | 0,061 (1) | 0,019 (1) |
| Très chaud | — | — | 0,019 (6) |

Deux cases sont comparables, et non une seule :
- **Tempéré :** 8ee9 perd 2,1 fois plus vite que 4f3c, mais l'écart n'est pas significatif (Mann-Whitney p = 0,11, 5 batteries). Surtout, ces 8ee9 passent 2,6 fois plus d'heures à SoC haut par EFC (2,99 contre 1,15) et sont plus froides (17 contre 26 °C), deux conditions qui accélèrent la perte (C3, C8).
- **Froid :** ddb3 perd moins vite que 4f3c, mais l'écart n'est pas significatif (p = 0,64, 3 batteries).

**Conclusion :** hypothèse confirmée dans son sens (8ee9 plus rapide que 4f3c en tempéré), mais pas démontrée. À conditions comparables, **aucune différence de vitesse n'est établie entre domaines**, et l'écart observé en tempéré s'explique par l'usage, sans qu'il faille invoquer la cellule. Les cases sont trop petites et les protocoles trop différents pour conclure à une chimie différente. C'est cohérent avec C2 : le modèle garde une partie de son avance sur un domaine jamais vu. À l'oral, dire « pas d'indice net de chimie différente », pas « même chimie ».
**Réponse des organisateurs (Raphael Le Lain, sam. 17 h 32) :** les trois domaines diffèrent par la **chimie, la capacité et le protocole d'essai** (la forme reste à confirmer). Notre résultat ne veut donc pas dire « même chimie ». Il dit qu'à température comparable, nos petits échantillons ne permettent pas de séparer leurs vitesses de vieillissement. Il confirme aussi que la charge à froid dégrade beaucoup l'état de santé (cohérent avec C3 et C8), et que la résistance interne monte en fin de vie, ce qui serait visible dans les données.
**Question ouverte :** B7 (le modèle connaissant le domaine) dira si une information propre à la cellule échappe à nos features.

## C9 — Résistance interne approchée : monte-t-elle avant le genou ? (Louis, sam. vers 17 h 45)

**Ce qu'on fait :** `34_c_resistance.py`. Nos données ne donnent pas la résistance interne, seulement des résumés par cycle. On l'approche par **R_app = v_std / i_std**, la variation de tension divisée par la variation de courant (en ohms). On la lisse sur 32 cycles et on la rapporte à son niveau du début de vie (après le rodage, comme en C6). On regarde trois choses :
- monte-t-elle avec l'âge ?
- suit-elle la baisse de SoH ?
- chez les 47 batteries avec genou (C6), sa hausse commence-t-elle **avant** le genou, et avec combien d'avance ?

**Pourquoi :** l'organisateur (Raphael Le Lain) confirme que la résistance interne monte en fin de vie et que ça se voit dans les données. Si elle monte avant le genou, c'est un signal d'alerte, et une feature possible pour B : `v_std` et `i_std` sont transmis au serveur.
**Hypothèse (écrite avant) :**
- R_app monte avec l'âge dans plus de 70 % des batteries, d'au moins +10 % en fin de suivi.
- Chez la majorité des batteries avec genou, elle dépasse +10 % avant le genou, avec une avance médiane d'au moins 100 EFC.
- Risque connu : `v_std` vient surtout de l'excursion de SoC (la tension suit la charge), pas de la résistance. Si R_app suit surtout `soc_std`, l'indicateur ne mesure pas ce qu'on veut. On contrôle donc aussi le lien entre R_app et `soc_std`.

**Observation (120 batteries utilisables ; contrôle à `soc_std` comparable : 110) :**

| | Toutes les lignes | Contrôle `soc_std` ±10 % |
|---|---|---|
| Hausse de R_app en fin de suivi (médiane) | +25 % | +20 % |
| Batteries à plus de +10 % en fin de suivi | 76 % | 74 % |
| Batteries où R_app monte avec l'âge | 98 % | 97 % |
| Spearman intra-batterie avec le SoH (médiane) | −0,97 | −0,96 |
| R_app au passage sous 80 % de SoH (médiane, quartiles) | +7 % (+2 à +12) | +5 % (+2 à +12) |
| Batteries avec genou : alerte +10 % avant le genou | 77 % (avance médiane 313 EFC) | 72 % (361 EFC) |
| Batteries **sans** genou : alerte un jour quand même | 75 % | 67 % |

- Par domaine, hausse en fin de suivi : 4f3c +26 %, 8ee9 +34 %, ddb3 +15 %.
- Lien de R_app brute avec `soc_std` : Spearman +0,32. Il existe, mais le contrôle ne change presque rien.
- Calcul complémentaire, non prévu dans l'hypothèse : entre deux CU, à temps écoulé égal, la hausse de R_app depuis le dernier CU dit-elle quelque chose de la perte de SoH ? Spearman partiel médian +0,11, positif chez 64 % des batteries. C'est faible. Le test est aussi limité : entre deux CU, `soh_pct` est une interpolation lisse, donc il y a peu à expliquer.
- Figure `figures/resistance.png`. À gauche, trois batteries avec genou (tirets : genou ; pointillés : +10 %). À droite, R_app selon le SoH pour les 120 batteries : la courbe est plate jusque vers 85 %, puis monte de plus en plus vite.

**Conclusion :**
- Première hypothèse confirmée : la résistance approchée monte avec l'âge chez presque toutes les batteries, et elle suit le SoH de très près. La hausse ne vient pas de l'excursion de SoC, puisqu'elle tient au contrôle.
- Seconde hypothèse confirmée en apparence seulement. L'alerte +10 % arrive bien avant le genou (environ 300 EFC), mais elle arrive aussi chez trois quarts des batteries sans genou. Ce n'est donc pas un signe propre au genou : **R_app est un thermomètre continu du vieillissement, pas une sirène d'effondrement.**
- À 80 % de SoH, la hausse n'est que de +5 à +7 %. L'indicateur devient surtout parlant après la fin de vie : il confirme l'usure plus qu'il ne l'annonce.
- Pour l'oral, la phrase juste : « la résistance interne, approchée par tension et courant, monte avec l'usure comme l'a dit l'organisateur ; c'est un second capteur de santé, mesurable à chaque cycle sans check-up ».

**Question ouverte, pour B (Rayan) :** ajouter au modèle une feature « R_app relative au début de vie » (`v_std / i_std`, médiane glissante, divisée par sa valeur des premiers cycles) et mesurer le score sur les 5 plis. Les arbres ne savent pas former un rapport entre deux colonnes : la feature doit être calculée. C'est le seul vrai test de son utilité pour la prédiction, et ce n'est pas le rôle C.

---

# Partie B — amélioration du LightGBM (Rayan)

Méthode commune : chaque script importe `exploration/04_lgbm.py` et remplace **une** pièce avant la validation 5 plis. Référence : 2,984 (4f3c 2,86 | 8ee9 3,83 | ddb3 3,92).
Prérequis ajouté : la garde `if __name__ == "__main__":` dans `04_lgbm.py`, sans laquelle chaque import relançait toute la validation.
Installation sur Mac : `brew install libomp` (sinon `import lightgbm` échoue), et `scikit-learn` est nécessaire pour `LGBMRegressor`.

## B9 — Quelle est l'ampleur du hasard ? (Rayan, sam. vers 17 h)

**Ce qu'on fait :** `17_b_bruit_graine.py` relance la même recette en ne changeant que la graine aléatoire (`random_state`), qui pilote le tirage des lignes et des colonnes de chaque arbre (`subsample`, `colsample_bytree`).
**Pourquoi :** sans connaître le bruit, on ne sait pas si un gain de 0,01 est une vraie amélioration.
**Hypothèse (écrite avant) :** l'écart entre graines est de quelques centièmes.
**Observation :** référence 2,984 (graine par défaut) | 3,008 (graine 1) | 3,000 (graine 2). Moyenne 2,997, écart max 0,024. ddb3 bouge de 3,92 à 4,14 : avec 10 batteries, un petit domaine est très sensible au hasard.
**Conclusion :** un gain de moins de ~0,03 n'est pas une preuve. On juge une idée sur plusieurs graines quand le gain est faible.

## B1 — Accélération (Rayan, sam. vers 16 h 30)

**Ce qu'on fait :** `06_b_acceleration.py` ajoute `accel_2_vs_all` (vitesse sur les 2 derniers CU moins vitesse sur toute la vie) et `ratio_2_vs_4`.
**Pourquoi :** C1 montre que l'erreur est maximale aux longs horizons ; une batterie qui accélère approche peut-être du genou.
**Hypothèse (écrite avant) :** gain net, surtout aux longs horizons.
**Observation :** MAE macro 2,978 | 4f3c 2,86 | 8ee9 3,66 | ddb3 3,90. Combiné à B6 : 2,937, moins bien que B6 seul (2,911).
**Conclusion :** rejeté. Gain de 0,006, dans le bruit (B9), et il dégrade B6. Les arbres calculent déjà ces écarts à partir de `slope_2`, `slope_4` et `slope_all`.

## B2 — Monotonie de la baisse avec l'horizon (Rayan, sam. vers 16 h 30)

**Ce qu'on fait :** `07_b_monotonie.py`. La contrainte de monotonie de LightGBM (`monotone_constraints`) **est refusée avec l'objectif L1** (« Cannot use monotone_constraints in regression_l1 objective »). On garde L1 et on impose la monotonie après la prédiction : en allant de la cible la plus proche à la plus lointaine, la baisse prédite ne peut que croître (maximum cumulé).
**Pourquoi :** le SoH ne remonte pas ; une prévision qui remonte avec l'horizon est absurde.
**Hypothèse (écrite avant) :** petit gain, en corrigeant quelques prévisions incohérentes.
**Observation :** MAE macro 2,986 | 4f3c 2,86 | 8ee9 3,83 | ddb3 3,92 (identique à la référence).
**Conclusion :** rejeté. Le modèle produit déjà des baisses quasi monotones : il n'y a presque rien à corriger.

## B3 — Une origine toutes les 8 lignes (Rayan, sam. vers 16 h 30)

**Ce qu'on fait :** `08_b_stride8.py` : `ORIGIN_STRIDE = 8` au lieu de 16, comme le serveur. Deux fois plus de paires d'entraînement (~1,7 million), entraînement deux fois plus long.
**Pourquoi :** plus d'exemples, et exactement les mêmes origines que le serveur.
**Hypothèse (écrite avant) :** petit gain ; des origines voisines se ressemblent beaucoup.
**Observation :** MAE macro 2,941 | 4f3c 2,80 | 8ee9 3,80 | ddb3 4,07. Combiné à B6 : voir la combinaison.
**Conclusion :** gain modeste seul (−0,04, environ deux fois le bruit), et ddb3 se dégrade. Gardé seulement parce qu'il s'additionne bien à B6 (voir la combinaison).

## B4 — 800 arbres, pas d'apprentissage divisé par 2 (Rayan, sam. vers 16 h 30)

**Ce qu'on fait :** `09_b_plus_arbres.py` : `N_TREES = 800`, `learning_rate = 0.025`.
**Pourquoi :** un apprentissage plus fin gagne souvent quelques centièmes.
**Hypothèse (écrite avant) :** petit gain.
**Observation :** MAE macro 3,011 | 4f3c 2,86 | 8ee9 3,89 | ddb3 4,19.
**Conclusion :** rejeté (dans le bruit, ou légèrement pire). Les réglages actuels sont déjà au bon niveau : le gain viendra des features, pas des réglages.

## B5 — Fenêtre d'usage de 64 cycles (Rayan, sam. vers 16 h 30)

**Ce qu'on fait :** `10_b_fenetre64.py` : `features.WINDOW = 64` au lieu de 32.
**Pourquoi :** une moyenne sur plus de cycles est moins bruitée.
**Hypothèse (écrite avant) :** petit gain.
**Observation :** MAE macro 2,979 | 4f3c 2,83 | 8ee9 4,03 | ddb3 4,04.
**Conclusion :** rejeté. Gain dans le bruit, et les deux petits domaines se dégradent : une fenêtre longue réagit trop tard quand les conditions d'usage changent.

## B6 — Features tirées de la chimie NMC/SiO (Rayan, sam. vers 16 h 45)

**Ce qu'on fait :** `12_b_chimie.py` ajoute 4 features à la fin d'`origin_features` :
- `soc_haut_est` = `soc_mean_recent + 2 × soc_std_recent` : le haut de la fenêtre de SoC (cathode NMC, SEI) ;
- `soc_bas_est` = `soc_mean_recent − 2 × soc_std_recent` : le bas de la fenêtre (silicium de l'anode) ;
- `stress_sei` = facteur d'Arrhenius (50 kJ/mol, référence 25 °C) × `soc_haut_est` : chaud **et** chargé ;
- `stress_plating` = `cold_hours_cumulative_per_efc × i_rms_recent` : froid **et** courant.
**Pourquoi :** un arbre ne sait pas multiplier deux features ; une combinaison de stress doit lui être donnée toute faite. C3 a montré que le froid et le SoC haut vont avec une perte rapide.
**Hypothèse (écrite avant) :** gain net, surtout sur les petits domaines, si ces mécanismes sont communs aux cellules.
**Observation :** MAE macro 2,911 | 4f3c 2,80 | 8ee9 3,90 | ddb3 3,55. Sur 3 graines : 2,911 | 2,944 | 2,894 (moyenne 2,916, contre 2,997 pour la référence) : **chaque graine de B6 bat chaque graine de la référence.**
**Conclusion :** **gardé**. Gain de −0,08 en moyenne, environ 3 fois le bruit, et surtout sur ddb3 (3,92 → 3,55). Injecter la connaissance des mécanismes améliore la prévision. 8ee9 varie entre 3,77 et 3,99 selon la graine : avec 6 batteries, ce domaine reste incertain. 50 kJ/mol est un ordre de grandeur, pas une valeur mesurée sur nos cellules.
**Question ouverte :** quelle feature porte le gain (importance C1 refaite avec B6) ? Ces features aident-elles en domaine jamais vu (C2 refait avec B6) ?

## B7 — Et si le modèle connaissait la cellule ? (exploration, Rayan, sam. vers 16 h 45)

**Ce qu'on fait :** `15_b_cellule_connue.py` donne au modèle le domaine (proxy de la chimie et de la cellule). **Interdit dans la soumission** : le serveur ne transmet pas `domain_id`.
**Pourquoi :** mesurer combien vaudrait cette information.
**Hypothèse (écrite avant) :** petit gain, surtout sur les petits domaines.
**Observation :** MAE macro 2,988 | 4f3c 2,86 | 8ee9 3,88 | ddb3 3,91 (identique à la référence).
**Conclusion :** connaître la cellule n'apporte **rien**. Nos features (CU passés, vitesses, usage) décrivent déjà ce qui distingue les cellules : le modèle s'appuie sur des mécanismes, pas sur l'identité de la cellule. C'est un bon signe pour le transfert vers une nouvelle cellule. Limite : 3 domaines seulement, dont 2 très petits.

## Combinaison — B6 + B3 (Rayan, sam. vers 17 h 15)

**Ce qu'on fait :** `11_b_combinaison.py` : features chimie (B6) + une origine toutes les 8 lignes (B3).
**Pourquoi :** deux idées gardées séparément ne s'additionnent pas toujours (B6 + B1 = 2,937, moins bien que B6 seul).
**Hypothèse (écrite avant) :** environ 2,87 ; les deux gains se recouvrent en partie.
**Observation :** MAE macro **2,838** | 4f3c 2,73 | 8ee9 3,82 | ddb3 3,48.
Avec une autre graine : 2,833 | 4f3c 2,74 | 8ee9 3,65 | ddb3 3,46. Le gain tient (moyenne 2,836 contre 2,997 pour la référence, soit −0,16).
**Conclusion :** **retenu pour la soumission.** −0,15 par rapport à 2,984, meilleur sur les 3 domaines. Les deux gains s'additionnent mieux que prévu : avec plus d'exemples, le modèle exploite mieux les nouvelles features. Coût : entraînement environ 2 fois plus long (voir B8).

**À intégrer par Kaouthar (K3) :**
1. Dans `mes_soumissions/lgbm/features.py` : ajouter `EA_SUR_R = 50000 / 8.314` et `T_REF = 298.15` en haut, et les 6 lignes de `origin_features_chimie` (`12_b_chimie.py`) juste avant `return f` dans `origin_features`.
2. Dans `exploration/04_lgbm.py` : `ORIGIN_STRIDE = 8`.
3. Relancer `python exploration/04_lgbm.py` : on doit retrouver **2,838**.

## B8 — Coût énergétique de l'entraînement (Rayan, sam. vers 17 h 30)

**Ce qu'on fait :** `16_b_impact.py` mesure avec `codecarbon` l'entraînement complet sur les 131 batteries, la machine ne faisant rien d'autre (MacBook, CPU seul, sans GPU ni cloud).
**Pourquoi :** critère « estimation des impacts » et « alternatives plus légères » du jury.
**Hypothèse (écrite avant) :** moins de 1 Wh ; la combinaison coûte environ 2 fois la référence (2 fois plus de paires).
**Observation :**

| Option | MAE (5 plis) | Entraînement complet | Énergie | Émissions |
|---|---|---|---|---|
| Persistance | 11,07 | aucun | 0 | 0 |
| LightGBM référence | 2,984 | 58 s | 0,27 Wh | 0,011 g CO2eq |
| LightGBM B6 + B3 (retenu) | 2,838 | 121 s | 0,59 Wh | 0,024 g CO2eq |

**Conclusion :** hypothèse vérifiée. Diviser l'erreur de la persistance par 4 coûte environ 0,6 Wh, soit à peu près une minute d'une ampoule LED de 40 W. La combinaison double le coût pour −5 % d'erreur : c'est acceptable, puisque l'entraînement ne se fait qu'une fois. `codecarbon` estime l'énergie à partir de la puissance du processeur (ordre de grandeur), et les émissions avec le mix électrique français, très bas carbone. Ces chiffres ne comptent ni la fabrication de l'ordinateur, ni les essais en laboratoire, qui dominent largement le cycle de vie.

## B10 — La combinaison B6 + B3 tient-elle sur un domaine jamais vu ? (Rayan, sam. vers 18 h 25)

**Ce qu'on fait :** `18_b_transfert_combinaison.py` : même protocole que C2 (entraîner sur 2 domaines, tester sur le 3e), avec la combinaison B6 + B3.
**Pourquoi :** B6 + B3 n'a été mesuré que sur des domaines connus (2,838). Avant de l'envoyer au serveur, il faut savoir s'il reste robuste sur une cellule nouvelle.
**Hypothèse (écrite avant) :** à peu près aussi bon que le LightGBM de base en domaine exclu (5,43), peut-être meilleur grâce aux features de mécanismes.
**Observation :**

| Domaine jamais vu | 4f3c | 8ee9 | ddb3 | Macro |
|---|---|---|---|---|
| LightGBM de base (C2) | 5,57 | 4,85 | 4,22 | 5,431 |
| B6 + B3 | **7,08** | 4,52 | 4,01 | **6,732** |

**Conclusion :** hypothèse fausse. Sur les deux petits domaines, la combinaison fait mieux (−0,3 et −0,2), mais sur 4f3c jamais vu, elle se dégrade fortement (+1,5). Ce cas est particulier : le modèle n'apprend alors que sur 16 batteries (8ee9 et ddb3), qui ne couvrent sans doute pas les températures de 4f3c (de 0 à 40 °C). Les features construites (Arrhenius, froid × courant) donnent alors des valeurs jamais vues à l'entraînement, et les arbres extrapolent mal. **Décision : on n'intègre pas B6 + B3 dans la soumission de 20 h**, qui garde le modèle de base, testé de bout en bout. À reprendre pour dimanche 9 h.
**Question ouverte :** est-ce B6 ou B3 qui dégrade 4f3c jamais vu ? Les tester séparément avec le même protocole.

---

# Soumission n°2 (Rayan, sam. soir)

Point de départ : `main` avec B6 + B3 intégrés par Kaouthar (soumission de 20 h). Validation du code intégré : **2,838** (graine 1 : 2,833), identique à `11_b_combinaison.py`. Domaine exclu : 6,73.
Nouveau lanceur `44_b_domaine_exclu.py <expérience>` : protocole C2 (2 domaines → le 3e) pour n'importe quelle variante.

## B13 — Qui dégrade le domaine jamais vu : B6 ou B3 ? (Rayan, sam. vers 22 h 30)

**Ce qu'on fait :** domaine exclu pour `main` sans les 4 features chimie (`42_b_sans_chimie.py`, = B3 seul), et pour `main` avec une origine toutes les 16 lignes (`43_b_stride16.py`, = B6 seul).
**Pourquoi :** question ouverte de B10.
**Hypothèse (écrite avant) :** les features chimie, parce qu'elles dépendent de la température.
**Observation :**

| Domaine jamais vu | 4f3c | 8ee9 | ddb3 | Macro |
|---|---|---|---|---|
| LightGBM de base (C2) | 5,57 | 4,85 | 4,22 | 5,431 |
| B3 seul (sans chimie) | 5,71 | 4,85 | 4,53 | 5,584 |
| B6 seul (chimie, origines /16) | 6,76 | 4,57 | 4,32 | 6,471 |
| B6 + B3 (`main`) | 7,01 | 4,52 | 4,01 | 6,732 |

**Conclusion :** hypothèse vérifiée. Ce sont les **features chimie** qui font chuter 4f3c jamais vu ; B3 n'y est pour presque rien. Elles aident sur 8ee9 et ddb3 jamais vus, mais pas sur 4f3c appris sur 16 batteries. Les organisateurs ont confirmé que les chimies diffèrent (NMC ou NCA) : des features calibrées sur une chimie se transfèrent mal à une autre.

## B11 — Résistance interne relative (Rayan, sam. vers 22 h 30)

**Ce qu'on fait :** `40_b_resistance.py` ajoute `r_hausse` (R_app récente / R_app de début de vie, entre 20 et 120 EFC) et `r_tendance` (R_app récente / 32 cycles avant), avec R_app = `v_std / i_std` (C9). Valeurs **relatives** seulement : la valeur absolue dépend de la taille de la cellule (médiane 0,19 Ω sur 4f3c, 0,07 Ω sur ddb3), ce serait une empreinte du domaine.
**Pourquoi :** l'organisateur confirme que la résistance monte en fin de vie ; C9 trouve une corrélation intra-batterie de −0,97 avec le SoH ; le modèle ne l'utilisait pas.
**Hypothèse (écrite avant) :** gain net, surtout aux longs horizons.
**Observation :** MAE macro 2,813 | 4f3c 2,70 | 8ee9 3,64 | ddb3 3,58. Domaine exclu 6,923.
**Conclusion :** gain de −0,025, de l'ordre du bruit. Seule, pas suffisante (domaine exclu un peu moins bon). Voir B14.

## B12 — Charge au froid (Rayan, sam. vers 22 h 30)

**Ce qu'on fait :** `41_b_charge_froid.py` ajoute la charge faite au froid, `charge_Ah` × (15 − T)/15 borné entre 0 et 1, en moyenne sur 32 cycles et cumulée par EFC.
**Pourquoi :** l'organisateur : « la charge à froid a tendance à beaucoup dégrader l'état de santé ». `stress_plating` mélangeait charge et décharge (`i_rms`).
**Hypothèse (écrite avant) :** gain, surtout sur les domaines froids.
**Observation :** MAE macro 2,813 | 4f3c 2,73 | 8ee9 3,59 | ddb3 3,35. Domaine exclu 7,016.
**Conclusion :** même gain que B11, de l'ordre du bruit. Voir B14.

## B14 — Résistance + charge au froid : retenu pour la soumission n°2 (Rayan, sam. vers 22 h 50)

**Ce qu'on fait :** `45_b_resistance_froid.py` : B11 + B12 par-dessus `main`.
**Pourquoi :** deux petits gains dans le bruit ; s'ils s'additionnent sur plusieurs graines, le gain devient crédible.
**Hypothèse (écrite avant) :** environ 2,79.
**Observation :**

| | Graine 0 | Graine 1 | Moyenne | Domaine exclu |
|---|---|---|---|---|
| `main` (soumission de 20 h) | 2,838 | 2,833 | 2,836 | 6,732 |
| B14 | 2,810 | 2,803 | 2,807 | 6,664 |

Par domaine (graine 0) : 4f3c 2,71 | 8ee9 3,74 | ddb3 3,42.
**Conclusion :** **retenu.** Gain modeste (−0,03, −1 %) mais régulier : chaque graine de B14 bat chaque graine de `main`, et le domaine exclu ne se dégrade pas (6,66 contre 6,73). Respecte la règle d'équipe « soumission 2 seulement si meilleure en validation ».

**Intégration et tests (soumission n°2) :**
- `mes_soumissions/lgbm/features.py` : fonctions `resistance_features` et `charge_froid`, 4 lignes à la fin d'`origin_features`. Vérifié identique à l'expérience sur 105 historiques (0 différence).
- `python exploration/04_lgbm.py` sur le code intégré : **2,810** | 4f3c 2,71 | 8ee9 3,74 | ddb3 3,42 (identique à l'expérience).
- Test honnête (modèle sans le pli 0, script officiel, Python 3.14 vierge) : **3,366**, contre 3,51 pour le premier LightGBM. Statut ok, 10,6 s d'inférence.
- Modèle final entraîné sur les 131 batteries (2,13 millions de paires, 32 features), testé dans un Python vierge : statut ok.

## Retour serveur — soumission n°1 et réponse des organisateurs (sam. soir)

**Score officiel de la soumission n°1** (`cesi_maker_samedi`, LightGBM B6 + B3 entraîné sur 131 batteries) :

| Statut | MAE macro par cellule | Inférence | Origines | Paires | Cellules |
|---|---|---|---|---|---|
| ok | **2,438** | 43,2 s | 9 396 | 1 021 594 | 70 |

**Lecture :**
- Ce score n'est pas comparable à notre validation croisée (2,838) : les 70 cellules du serveur sont un autre échantillon, qu'on n'a jamais vu. Notre faux serveur (3,37–3,51) était plutôt pessimiste.
- Le gain de la soumission n°2 en validation (−0,03) reste dans l'ordre du bruit de graine (±0,02). On ne promet donc pas de chiffre serveur : on dit « gain régulier en validation, pas de dégradation sur domaine jamais vu ».
- 43 s d'inférence pour 9 396 origines : argument pour la partie sobriété.

**Réponse des organisateurs (discussion sur la résistance et l'effondrement) :**
- En fin de vie, la capacité est souvent plus de 20 % sous sa valeur initiale (critère classique : SoH ≈ 80 %).
- La résistance interne tend à augmenter avant l'effondrement, et la tension peut renseigner sur un effondrement à venir.
- Le document sur les batteries Li-ion fourni répondrait à une bonne partie des questions de Daher.

**Ce qu'on en retient pour l'oral :**
- Ça appuie physiquement l'ajout de la résistance relative (B11) dans la soumission n°2.
- Nuance à préparer : notre résistance approchée (v_std / i_std, C9) suit l'usure mais n'annonce pas clairement le genou. Ce n'est pas une contradiction : c'est un indicateur indirect et bruité, pas une vraie mesure de résistance.
- Piste « avec plus de temps » : des features de tension plus fines pour détecter l'approche du genou.
## B15 — Courbe physique calée sur chaque batterie (dim. vers 9 h 40)

**Ce qu'on fait :** `46_k_courbe_physique.py` ajoute à B14 une loi a·√EFC + b·EFC ajustée sur les CU passés de chaque batterie (a, b ≥ 0, moindres carrés positifs), et la baisse qu'elle prévoit à l'horizon (`drop_phys`).
**Pourquoi :** la croissance de la SEI suit à peu près une racine du temps ; cette loi devait guider les longs horizons et expliquer l'amortissement ajouté à la main dans la pente de C.
**Hypothèse (écrite avant) :** gain sur les 5 plis et meilleur transfert.
**Observation :** 5 plis 2,812 (4f3c 2,70 | 8ee9 3,70 | ddb3 3,58), contre 2,810. Domaine exclu : 4f3c 7,64 | 8ee9 4,84 | ddb3 4,12, soit 7,24 en moyenne par batterie, contre 6,66.
**Conclusion :** rejeté. Aucun gain en domaine connu (LightGBM retrouve déjà la forme avec les vitesses et `drop_lin2`) et un transfert nettement dégradé sur les trois domaines. Hypothèse : les paramètres a et b dépendent de la chimie et du protocole, et les seuils appris ne se transfèrent pas. Même constat que B13 : ce qui se transfère, ce sont les grandeurs relatives à la batterie elle-même.
**Note de méthode :** un premier calcul du transfert en moyenne de domaines (5,53) n'était pas comparable à la référence, calculée en moyenne de batteries ; corrigé dans `banc.py`.
## B16 — Tension à SoC égal ( dim. vers 10 h)

**Ce qu'on fait :** `47_k_tension_soc.py` apprend pour chaque batterie sa relation tension = f(SoC) en début de vie (20 à 120 EFC), puis mesure l'écart de la tension récente à cette relation (`v_ecart_soc`) et son évolution sur 32 cycles (`v_ecart_tendance`). Grandeurs relatives à la batterie, indépendantes de la chimie.
**Pourquoi :** Mathilde Motard : « regarder la tension peut donner une indication sur l'effondrement ».
**Hypothèse (écrite avant) :** petit gain, surtout aux longs horizons.
**Observation :** 5 plis 2,822 (4f3c 2,71 | 8ee9 3,72 | ddb3 3,60), contre 2,810. Domaine exclu : 4f3c 7,45 | 8ee9 4,69 | ddb3 4,33, soit 7,085 en moyenne par batterie, contre 6,664 (confirmé par le contrôle : la référence redonne 6,664 dans le même banc).
**Conclusion :** rejeté. Aucun gain en domaine connu. Hypothèse : la tension moyenne d'un résumé mélange charge et décharge, et l'effet de la résistance s'y compense ; le signal est noyé, comme pour la résistance approchée de C9. Une mesure à SoC et courant fixés (un repos, ou un pulse) serait plus parlante : c'est ce que font les vraies mesures d'impédance du KIT.

## Contrôle du banc d'essai ( dim. vers 10 h 40)

**Ce qu'on fait :** `48_k_controle_banc.py` passe la référence B14, sans aucune modification, dans le banc `banc.py` (5 plis + chaque domaine exclu à tour de rôle).
**Pourquoi :** B15 et B16 dégradaient tous deux le transfert d'environ un demi-point. Sans contrôle, on ne pouvait pas exclure une différence de protocole entre notre banc et les scripts de Rayan.
**Hypothèse (écrite avant) :** 2,810 sur 5 plis ; environ 6,66 en domaine exclu si le banc est fidèle.
**Observation :** 5 plis 2,810 (4f3c 2,71 | 8ee9 3,74 | ddb3 3,42). Domaine exclu 4f3c 7,01 | 8ee9 4,54 | ddb3 3,93, soit 6,664 en moyenne par batterie. Identique au journal, au millième.
**Conclusion :** le banc est fidèle. Les dégradations du transfert de B15 (+0,58) et de B16 (+0,42) sont réelles, et touchent les trois domaines :

| Domaine exclu | Contrôle B14 | B15 courbe physique | B16 tension à SoC égal |
|---|---|---|---|
| 4f3c | 7,01 | 7,64 | 7,45 |
| 8ee9 | 4,54 | 4,84 | 4,69 |
| ddb3 | 3,93 | 4,12 | 4,33 |
| Moyenne par batterie | 6,664 | 7,24 | 7,085 |

**Note de méthode :** le transfert se calcule en moyenne **par batterie** (chaque batterie pèse autant, comme le score), pas en moyenne des trois domaines. Un premier calcul de B15 en moyenne de domaines (5,53) n'était pas comparable à la référence ; `banc.py` a été corrigé.
## B17 — Apprendre la vitesse de baisse au lieu de la baisse ( dim. vers 11 h)

**Ce qu'on fait :** `49_k_cible_vitesse.py` : la cible devient la baisse divisée par l'horizon depuis le dernier CU (points/EFC) ; la prédiction est la vitesse prédite multipliée par l'horizon. Poids multipliés par l'horizon, pour que l'erreur optimisée reste la MAE sur le SoH.
**Pourquoi :** les plus grosses erreurs sont aux longs horizons (C1), et les arbres n'extrapolent pas ; multiplier une vitesse par l'horizon devait extrapoler naturellement.
**Hypothèse (écrite avant) :** gain sur les 5 plis et meilleur transfert.
**Observation (même banc que le contrôle) :** 5 plis 3,078 (4f3c 2,86 | 8ee9 4,27 | ddb3 4,89), contre 2,810. Domaine exclu 4f3c 9,70 | 8ee9 4,44 | ddb3 6,90, soit 9,248 en moyenne par batterie, contre 6,664.
**Conclusion :** rejeté, nettement. Multiplier par l'horizon amplifie la moindre erreur de vitesse aux longs horizons, et l'effondrement est spectaculaire sur un domaine inconnu. Avec la baisse comme cible, LightGBM reste borné par ce qu'il a observé : l'absence d'extrapolation est un garde-fou, pas un défaut. Même constat que la pente sans amortissement (8,07) et que B15 : forcer l'extrapolation dégrade le transfert.