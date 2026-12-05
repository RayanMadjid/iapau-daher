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