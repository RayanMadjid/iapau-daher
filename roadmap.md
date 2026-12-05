# Etape 1 : 01_decouverte.py
## Ce que fait le script

Il ouvre train.parquet et en fait un état des lieux, sans rien modifier :

- la taille du tableau (lignes × colonnes) ;
- le type de chaque colonne (nombre, texte, vrai/faux) ;
- le nombre de batteries, et leur répartition par domaine (source de données) ;
- la longueur de l'historique de chaque batterie ;
- les valeurs manquantes ;
- un aperçu des premières lignes d'une batterie.
## Pourquoi on l'a lancé

Avant de construire un modèle, il faut connaître sa matière première. Sans ça, on risque de :

- choisir un modèle inadapté (trop gros pour si peu de données, par exemple) ;
- se faire piéger par des valeurs manquantes qui font planter le code ;
- ne pas voir qu'un domaine est presque vide.
## Ce qu'on a observé
- 131 batteries au total.
- 3 domaines très déséquilibrés : 115, 10 et 6 batteries.
- Des historiques de 39 à 4 778 lignes selon la batterie.
- Aucune valeur manquante, alors que la documentation en annonçait.
- soh_last_cu reste fixe entre deux check-ups, pendant que le vrai SoH baisse.
- Certaines batteries sont testées au froid (~4 °C).
## Ce qu'on en conclut
Observation	Conséquence pour le projet
- Peu de batteries ->	On privilégie des modèles simples, qui apprennent bien avec peu d'exemples
- Domaines déséquilibrés ->	On doit vérifier le score domaine par domaine, pas seulement la moyenne globale
- Longueurs très variables	: Les batteries courtes comptent autant que les longues dans le score -> il ne faut pas les négliger
- Pas de valeurs manquantes :	Le code est simple pour l'instant, mais on prévoit quand même un cas de secours dans predict
- soh_last_cu en escalier	 ->  Entre deux mesures, le modèle doit deviner la baisse. C'est le cœur du problème.

#### La question que ça ouvre : on sait à quoi ressemblent les données, mais on ne sait pas encore ce qu'est un « bon » score. C'est l'objet de l'étape 2.

# Etape 2 (avant lancement) : validation.py + 02_baselines.py
## Ce que fait le script
Il range les 131 batteries en 5 groupes (les plis), et sauvegarde ce rangement dans folds.csv.
### Comment on construit les plis ?
Il y a trois critères. Chacun répond à un risque précis.

#### Critère 1 : on découpe par batterie entière, jamais par ligne

Toutes les lignes d'une même batterie vont dans le même pli.

- deux lignes voisines d'une batterie se ressemblent énormément (le cycle 500 et le cycle 501, c'est presque pareil). Si le cycle 500 était à l'entraînement et le cycle 501 au test, le modèle « reconnaîtrait » la batterie, et le score serait faussement bon. Sur le serveur, les batteries sont toutes nouvelles, donc on reproduit cette situation.

#### Critère 2 : chaque domaine est réparti sur les 5 plis (stratification)

- le domaine 8ee9 n'a que 6 batteries. Avec un tirage au hasard sur les 131, un pli pourrait n'en contenir aucune, et un autre en contenir 4. On ne pourrait plus mesurer correctement le score sur ce domaine. Stratifier, c'est garantir que chaque pli est un petit modèle réduit du jeu complet.

##### Comment le code le fait 
(for _, ids in cells.groupby(cells)) : il traite les domaines un par un. 
Pour chacun, il mélange les batteries, puis les distribue à tour de rôle, comme on distribue des cartes : pli 0, 1, 2, 3, 4, 0, 1… C'est ce que fait np.arange(len(shuffled)) % N_FOLDS : le % (modulo) donne le reste de la division par 5, ce qui fait tourner les numéros de 0 à 4.

Concrètement :

Domaine	Batteries	Répartition
4f3c	115	23 par pli
ddb3	10	2 par pli
8ee9	6	1 par pli, sauf un pli qui en a 2

Chaque pli contient donc 26 ou 27 batteries, avec les 3 domaines représentés.

#### Critère 3 : un hasard reproductible (graine fixe + fichier sauvegardé)

- le mélange est aléatoire, pour ne pas introduire de biais (par exemple « les premières batteries par ordre alphabétique »). Mais avec SEED = 42, le mélange donne toujours le même résultat. Et comme il est sauvegardé dans folds.csv, toute l'équipe utilise exactement les mêmes plis. Si ton coéquipier annonce 8,5 et toi 9,0, la différence vient du modèle, pas du découpage.

##### Pourquoi 5 plis ?

C'est un compromis. À chaque tour, on entraîne sur 80 % des batteries et on teste sur 20 %. Au bout des 5 tours, chaque batterie a été testée une fois. Avec plus de plis, ce serait plus précis mais plus lent. Avec moins, on entraînerait sur trop peu de données.

### ce que fait le script 


Il teste deux règles très simples :
- A, « rien ne change » : le SoH futur reste égal à la dernière mesure ;
- B, « même vitesse pour toutes » : chaque batterie perd le même nombre de points par cycle.\
Il calcule l'erreur de chaque règle exactement comme le serveur.
### Pourquoi on le lance
- Pour avoir un thermomètre fiable. \
Sans protocole commun, impossible de savoir si une idée améliore vraiment les choses.
- Pour avoir une ligne de départ. \
Un modèle de ML qui ne bat pas ces règles simples ne sert à rien. Le score des baselines, c'est la barre à dépasser.
- Pour ne jamais tricher sans le savoir. \
Chaque batterie est testée par un modèle qui ne l'a jamais vue, comme ce sera le cas sur le serveur.
### Ce qu'on a observé
1. Le résultat est surprenant : « ne rien prévoir » bat la baseline fournie, avec une erreur 2,4 fois plus petite. 

2. Pourquoi B se trompe autant ? \
Hypothèse à vérifier : la vitesse apprise est trop forte. \
On peut la voir dans submissions/mean_rate/weights.json : environ 0,079 point par EFC. \
Sur un horizon de 500 EFC, B prédit donc une chute de près de 40 points. \
Le calcul fait la moyenne des vitesses de chaque batterie, et chaque batterie compte autant. \
Les batteries qui meurent vite ont des vitesses énormes, et elles tirent la moyenne vers le haut. \
Une règle unique est forcément trop rapide pour les batteries lentes.

3. La persistance se trompe moins, mais 11 points, c'est encore beaucoup. \
Elle se trompe toujours dans le même sens : elle ne prévoit jamais de baisse, alors que le SoH baisse toujours.

4. La barre à battre est fixée à 11,07. Tout modèle doit faire mieux.

La question que ça ouvre : la bonne réponse est quelque part entre « pas de baisse » (A) et « la même baisse pour tout le monde » (B). Il faut une baisse adaptée à chaque batterie. C'est le rôle du ML (étape 4).

# Étape 3 : la soumission de secours
1- **On a transformé la règle « persistance » en vraie soumission** (mes_soumissions/persistance/) :\
- submission.py, avec les deux fonctions exigées par le serveur : load_model(), qui ne charge rien puisque la règle n'apprend rien, et predict(), qui renvoie le dernier SoH mesuré pour toutes les cibles ;
- un cas de secours : si aucun CU n'a été mesuré, on prédit 100 % ;
- requirements.txt, qui liste les bibliothèques à installer (numpy, pandas).

2- **On a fabriqué un faux serveur** (03_faux_serveur.py). 
\
On a pris les 27 batteries du pli 0, on les a écrites dans un test.parquet, et on a copié schema.json à côté. Ça reproduit exactement les fichiers que le vrai serveur garde secrets.

3- **On a calculé le score de deux façons sur ces mêmes 27 batteries** :
avec notre module validation.py ;
avec le script officiel evaluate_submissions.py, qui crée un environnement Python neuf, installe les dépendances, lance submission.py et calcule le score.
### Pourquoi on l'a fait
- ** Avoir un filet de sécurité** . Une soumission valide existe dès midi. Si la suite échoue, on a quelque chose à envoyer à 20 h.
- ** Vérifier notre thermomètre** . Tout l'après-midi, on va juger nos idées avec validation.py. Il fallait prouver qu'il calcule le même score que le serveur. Sinon, on risquait d'optimiser un mauvais chiffre.
- ** Tester la mécanique de soumission** . Installation des dépendances, format de sortie, gestion des cas limites : une seule erreur et la soumission échoue sur le serveur. Mieux vaut le découvrir chez soi.
### Hypothèses avant d'observer
- **H1**  : les deux calculs donnent le même score, puisque validation.py recopie la logique du script officiel.
- **H2** : la soumission s'installe et s'exécute sans erreur.
- **H3**  : le score sur le pli 0 est proche de la moyenne des 5 plis (11,07), sans être forcément identique.
### Ce qu'on a observé
- Notre calcul donne 11,391, le script officiel aussi : identique au millième, domaine par domaine. → H1 confirmée.
- Statut ok, aucune erreur d'installation. → H2 confirmée.
- Le pli 0 donne 11,39, contre 11,07 en moyenne. Le domaine ddb3 est à 19,07 sur ce pli, mais avec seulement 2 batteries. → H3 confirmée, avec un écart notable.
- 451 110 paires pour 27 batteries, soit ~16 700 par batterie. Temps de prédiction : 4,3 s.
### Ce qu'on en conclut
- Notre validation locale reproduit le serveur. On peut lui faire confiance pour comparer nos modèles.
- On a une soumission de secours à 11,07, 2,4 fois meilleure que la baseline fournie.
- Un seul pli ne suffit pas pour juger : les scores varient de quelques dixièmes d'un pli à l'autre. On comparera toujours sur les 5 plis.
- Les longs horizons pèsent lourd dans le score, vu le nombre de paires par batterie.
- Le temps de calcul n'est pas une contrainte.

#### La question que ça ouvre  : la persistance ne prévoit jamais de baisse, alors que le SoH baisse toujours. Comment prévoir une baisse adaptée à chaque batterie ? → Étape 4.
# Étape 4 : le premier modèle de ML (LightGBM)
On apprend à LightGBM : **« vu l'état et l'histoire de cette batterie, de combien de points va-t-elle baisser d'ici l'EFC demandé ? »**
### Les 6 choix de conception, et pourquoi
1. On prédit la baisse depuis le dernier CU, pas le SoH lui-même.\
On connaît déjà le point de départ, le dernier SoH mesuré. Le modèle n'a qu'à apprendre la partie inconnue, la baisse. C'est plus facile que de deviner un SoH absolu.

2. L'horizon est compté depuis le dernier CU (h_cu). Le dernier point mesuré date souvent de plusieurs dizaines d'EFC avant l'origine. C'est depuis lui que la baisse s'accumule.

3. Les features répondent à trois questions :

- **Où en est la batterie** ? --->	soh_cu (dernier SoH mesuré), efc_origin, age_days, n_cu
- **À quelle vitesse se dégrade-t-elle** ? --->	slope_2, slope_4, slope_all : sa vitesse de baisse sur ses 2 derniers CU, ses 4 derniers, et tous. Plus drop_lin2, la baisse que donnerait la vitesse récente.
- **Comment est-elle utilisée ?** --->	Température, SoC, courant, temps de repos sur les 32 derniers cycles. Heures au chaud, au froid, à SoC élevé et à fort courant, ramenées par EFC.

On ramène les compteurs cumulés par EFC pour qu'ils décrivent un régime d'utilisation plutôt que l'âge. Sans ça, ils grossiraient juste avec le temps.

4. Les exemples d'entraînement imitent le serveur : des origines tout au long de la vie de chaque batterie, et des cibles toutes les 8 lignes jusqu'à la fin. Pour aller plus vite, on prend une origine toutes les 16 lignes au lieu de 8.

5. Chaque batterie pèse autant dans l'entraînement. Une batterie longue produit énormément de paires. Sans correction, le modèle apprendrait surtout les batteries longues, alors que le score donne le même poids à chaque batterie. On donne donc à chaque paire un poids égal à 1 divisé par le nombre de paires de sa batterie.

6. La fonction d'erreur est la MAE (objective="l1"). On entraîne le modèle avec la même mesure que celle du score.

## comment on passe de train.parquet à un modèle qui prédit la baisse de SoH.
### Temps 1 : le but de l'entraînement
On cherche une fonction qui prend en entrée une description de la batterie et de la question posée, et qui renvoie la baisse de SoH attendue.

f(état de la batterie, vitesse de dégradation, conditions d'usage, horizon)  →  baisse en points

Personne ne connaît cette fonction. LightGBM va la construire à partir d'exemples dont on connaît la bonne réponse.
### Temps 2 : fabriquer les exemples (build_pairs)
Le fichier train.parquet n'est pas directement un jeu d'exemples « question → réponse ». Il faut le transformer.

Pour chaque batterie d'entraînement, on se place à plusieurs origines, une toutes les 16 lignes. À chaque origine, on se pose les mêmes questions que le serveur : « quel sera le SoH 8 lignes plus loin ? 16 lignes ? 24 ? … jusqu'à la fin ? »

Chaque couple (origine, cible) devient une ligne d'exemple.

Ordre de grandeur pour une batterie de 1 000 lignes : environ 62 origines. La première a ~124 cibles devant elle, la dernière presque aucune. Au total, ça fait environ 3 900 exemples pour une seule batterie. Sur les ~105 batteries d'un pli d'entraînement, on arrive aux 800 000 à 900 000 paires que tu as vues s'afficher.

Pourquoi imiter le serveur : un modèle apprend bien ce qu'on lui montre. Si on l'entraînait uniquement sur des horizons courts, il serait mauvais sur les longs, alors que ce sont eux qui dominent le score (on l'a vu à l'étape 3).

Pourquoi 16 et pas 8 comme le serveur : pour diviser par deux le temps de calcul. Deux origines voisines donnent des exemples presque identiques, donc on perd très peu d'information.

### Temps 3 : les 24 features de chaque exemple (features.py)
Chaque ligne d'exemple est décrite par 24 nombres, répartis en 4 groupes.

**Groupe 1, où en est la batterie (6 features)**

soh_cu	--> Dernier SoH mesuré\
efc_cu -->	EFC de ce dernier CU\
efc_origin -->	EFC à l'origine (l'usure actuelle)\
age_days -->	Âge en jours\
n_cu -->	Nombre de CU déjà mesurés\
days_per_efc -->	Jours par cycle. Grand = batterie peu utilisée, donc vieillissement surtout calendaire.

**Groupe 2, à quelle vitesse elle se dégrade (3 features)**

On retrouve tous les CU passés dans l'historique, puis on trace la droite qui passe au mieux par les derniers points (c'est ce que fait np.polyfit). La pente de cette droite, c'est la vitesse de baisse en points par EFC.

- slope_2 : la vitesse sur les 2 derniers CU, c'est-à-dire la tendance récente ;
- slope_4 : sur les 4 derniers, la tendance moyen terme ;
- slope_all : sur tous les CU, la tendance de toute la vie.

Pourquoi trois vitesses : en les comparant, le modèle peut détecter une accélération. Si slope_2 est bien plus grande que slope_all, la batterie se dégrade plus vite qu'avant : c'est peut-être le début du genou.

**Groupe 3, comment elle est utilisée (12 features)**

- 8 moyennes sur les 32 derniers cycles : température moyenne et maximale, SoC moyen et sa variation, courant efficace, fraction de repos, durée des cycles, tension moyenne. Elles décrivent le régime actuel.
- 4 compteurs ramenés par EFC : heures à SoC élevé, au chaud, au froid, à fort courant, divisées par le nombre de cycles. Elles décrivent la proportion de « mauvais traitements », ce qui relie aux mécanismes physiques du cours.

**Groupe 4, la question posée (3 features)**

- h_cu : la distance entre le dernier CU et la cible, l'horizon réel ;
- h_origin : la distance entre l'origine et la cible ;
- drop_lin2 : slope_2 × h_cu, la baisse que prédirait une simple règle de prolongation. On donne au modèle une « première estimation » qu'il peut corriger.

### Temps 4 : la réponse attendue (la cible)

Pour chaque exemple : baisse réelle = soh_cu − SoH réel à la cible.

Exemple fictif, pour illustrer : le dernier CU mesure 92,0 %, et à la cible le vrai SoH est 88,5 %. La cible vaut alors 3,5.

**Pourquoi la baisse et pas le SoH directement** : on connaît déjà le point de départ. Le modèle se concentre sur l'inconnue. Et une baisse de 3,5 points a le même sens pour une batterie à 95 % que pour une à 70 %, ce qui rend les exemples plus comparables entre eux.

### Temps 5 : le poids de chaque exemple

**Le problème** : une batterie de 4 778 lignes produit des dizaines de milliers d'exemples, alors qu'une de 39 lignes en produit une poignée. 

Sans correction, le modèle apprendrait presque uniquement les longues batteries.

Or le score donne le même poids à chaque batterie. On donne donc à chaque exemple un poids égal à 1 divisé par le nombre d'exemples de sa batterie. Chaque batterie totalise ainsi le même poids, quelle que soit sa longueur. 

On aligne l'entraînement sur la façon dont on est noté.

### Temps 6 : comment LightGBM apprend
**L'arbre de décision**

Un arbre pose une suite de questions de type oui/non sur les features :

h_cu > 300 ?\
├─ oui → slope_2 > 0,05 ?\
│        ├─ oui → baisse prédite : 18 points\
│        └─ non → baisse prédite : 7 points\
└─ non → …

LightGBM choisit lui-même les questions et les seuils qui réduisent le plus l'erreur. Un seul arbre reste grossier.

**Le boosting** : 400 arbres qui se corrigent \
Le premier arbre fait une prédiction approximative.\
On calcule ses erreurs sur tous les exemples.\
Le deuxième arbre apprend à prédire ces erreurs, pour les corriger.\
Le troisième corrige les erreurs restantes, et ainsi de suite, 400 fois.

La prédiction finale est la somme de toutes ces petites corrections. On peut y voir 400 apprentis : chacun ajuste un peu le travail du précédent.

#### Les réglages utilisés, et pourquoi
|Paramètre|	Valeur|	Rôle| 
| --- | --- | --- |
|n_estimators|	400	|Nombre d'arbres|
|learning_rate|	0,05|	Chaque arbre ne corrige que 5 % de l'erreur. Des petits pas évitent de sur-corriger.|
|num_leaves|	31|	Nombre maximal de feuilles par arbre, c'est-à-dire sa complexité|
|min_child_samples|	200|	Une feuille doit contenir au moins 200 exemples. Ça empêche d'apprendre des cas isolés par cœur.|
|subsample|	0,8|	Chaque arbre ne voit que 80 % des exemples, tirés au hasard. Ça le force à généraliser.|
|colsample_bytree|	0,8|	Chaque arbre ne voit que 80 % des features. Même idée.|
|objective|	"l1"|	L'erreur minimisée est la MAE, la même que le score|

Ces valeurs sont des réglages de départ raisonnables, pas des valeurs optimisées. Les ajuster est une expérience possible pour plus tard.

**"l1" compte** : en minimisant la MAE, le modèle apprend à prédire la médiane des baisses possibles. C'est la meilleure stratégie pour ce score. C'est aussi plus robuste face aux batteries extrêmes qui s'effondrent.

**Les valeurs manquantes** : quand une batterie n'a qu'un CU, slope_2 est vide (NaN). LightGBM sait gérer ça : il apprend tout seul dans quelle branche envoyer les cas vides.

## La prédiction, une fois entraîné

Pour une nouvelle batterie et une origine donnée :

- origin_features calcule l'état à partir de l'historique reçu ;
- pair_features crée une ligne par EFC cible demandé ;
- le modèle prédit la baisse pour chaque ligne ;
- SoH prédit = soh_cu − baisse, avec une baisse jamais négative, puisque le SoH ne remonte pas.
### Ce qu'on a choisi à la main (les expériences possibles pour plus tard)
La liste des 24 features ;
la fenêtre de 32 cycles pour décrire l'usage ;
les réglages de LightGBM ;
le pas de 16 pour les origines.

Chacun de ces choix peut devenir une expérience.