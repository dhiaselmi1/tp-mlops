# Rendu — TP MLOps (tp-mlops)

Projet fil rouge : classifieur de vins (jeu Wine, 178 vins, 13 mesures chimiques, 3 cépages).

**Dépôt GitHub :** https://github.com/dhiaselmi1/tp-mlops

## Partie 1 — Données versionnées et pipeline reproductible

**Livrable 1** : `dvc.yaml`, `dvc.lock`, `params.yaml`, `src/preparer.py`, `src/valider.py` (dans le dépôt).

**Livrable 2 — `dvc repro` et validation bloquante** (capture 1, terminal réel, voir ci-dessous) :
```
$ python src/preparer.py
178 lignes, 14 colonnes écrites dans data/vins.csv

$ python src/valider.py data/vins.csv
(aucune sortie)            code sortie: 0

$ python src/valider.py data/corrompu.csv     # ~19 % de valeurs manquantes injectées sur 'alcohol'
ERREUR QUALITÉ : alcohol : 19% de valeurs manquantes
code sortie: 1

$ dvc repro -f
Running stage 'preparer':
> python src/preparer.py
178 lignes, 14 colonnes écrites dans data/vins.csv

Running stage 'valider':
> python src/valider.py data/vins.csv

Running stage 'entrainer':
> python src/entrainer.py
Meilleur run : n_estimators=50, max_depth=3, accuracy test=1.000
Use `dvc push` to send your updates to remote storage.
```
(`data/corrompu.csv` : fixture de démonstration, dérivée de `data/vins.csv` avec des valeurs
manquantes injectées aléatoirement sur `alcohol` — ne fait pas partie du pipeline DVC.)

**Livrable 3 — Réponses aux questions**

1. Après `dvc add data/vins.csv` puis commit, Git contient seulement `data/vins.csv.dvc` (hash MD5,
   taille, chemin), `data/.gitignore` (qui exclut `vins.csv` du suivi Git) et la config DVC
   (`.dvc/config`). Les données réelles sont dans le cache local `.dvc/cache` et dans le remote
   `../dvc-stockage` (un simple dossier local pour ce TP), rangées sous leur hash.
2. Après modification d'une valeur dans `data/vins.csv`, `dvc status` signale
   `data/vins.csv.dvc: changed outs: modified: data/vins.csv` : le hash du fichier ne correspond
   plus au pointeur committé. `dvc checkout data/vins.csv.dvc --force` restaure le fichier à la
   version pointée par Git ; `dvc add` puis un nouveau commit Git valideraient au contraire cette
   nouvelle version.
3. En passant du suivi manuel (`dvc add`) au pipeline déclaratif (`dvc.yaml`), seule l'étape
   `entrainer` dépend de `params.yaml` (section `entrainement`) : si on modifie uniquement
   `max_depth`, `dvc repro` ne relance que `entrainer` et saute `preparer` et `valider`, dont les
   dépendances n'ont pas changé. `dvc.lock` enregistre le hash de toutes les entrées/sorties : un
   collègue qui l'a en commun obtient exactement les mêmes résultats.

## Partie 2 — Tracking MLflow (TP 4)

**Livrable 1 — tableau des 9 runs** (triés par `cv_mean`, extrait avec `mlflow.search_runs`) :

| run | n_estimators | max_depth | acc_train | acc_test | cv_mean |
|---|---|---|---|---|---|
| rf-200-10 | 200 | 10 | 1.000 | 1.000 | 0.9862 |
| rf-200-6  | 200 | 6  | 1.000 | 1.000 | 0.9862 |
| rf-100-10 | 100 | 10 | 1.000 | 1.000 | 0.9862 |
| rf-100-6  | 100 | 6  | 1.000 | 1.000 | 0.9862 |
| rf-100-3  | 100 | 3  | 1.000 | 1.000 | 0.9862 |
| rf-50-10  | 50  | 10 | 1.000 | 1.000 | 0.9862 |
| rf-50-6   | 50  | 6  | 1.000 | 1.000 | 0.9862 |
| rf-50-3 (retenu) | 50 | 3 | 1.000 | 1.000 | 0.9862 |
| rf-200-3  | 200 | 3  | 1.000 | 1.000 | 0.9791 |

**Livrable 2 — Réponses aux questions**

1. Le jeu de test contient 36 vins (20 % de 178, arrondi). Avec un échantillon aussi petit, le pas
   d'accuracy possible est de 1/36 ≈ 0,028 : deux modèles qui ne se trompent que sur des vins
   différents, ou qui ne se trompent pas du tout, obtiennent exactement la même accuracy. Ici, les 9
   runs atteignent tous `acc_test = 1.000` : sur ce split précis, aucune configuration ne se trompe,
   ce qui explique l'identité parfaite des scores plutôt qu'une coïncidence suspecte.
2. `acc_train = 1.000` pour les 9 runs, contre une validation croisée (`cv_mean`) comprise entre
   0,9791 et 0,9862. L'écart entre apprentissage et validation est donc faible (≈ 1 à 2 points), ce
   qui n'est pas le signe d'un sur-apprentissage préoccupant pour ce jeu de données : le Wine dataset
   est petit et linéairement très séparable, et une forêt aléatoire mémorise facilement
   l'entraînement sans que cela dégrade la généralisation mesurée par la validation croisée.
3. Configuration retenue : **rf-50-3** (`n_estimators = 50, max_depth = 3`). Huit configurations sur
   neuf sont ex æquo à `cv_mean = 0,9862` ; conformément à la règle « à performance égale, choisir le
   modèle le plus simple », `src/entrainer.py` retient automatiquement la plus légère d'entre elles.

[CAPTURE:tp-mlflow-compare.png|Interface MLflow — expérience "vins-classification" : les 9 runs réels tracés, colonnes n_estimators/max_depth/acc_train/acc_test/cv_mean, triés par cv_mean]

**Livrable 3 — registre** :
```
$ python src/enregistrer.py
Successfully registered model 'classifieur-vins'.
Created version '1' of model 'classifieur-vins'.
classifieur-vins v1 -> alias @champion
Rechargé depuis le registre : PyFuncModel
```
Interface MLflow vérifiée : `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` répond
HTTP 200 sur `http://localhost:5000`.

**Réponse à la question 4** : pour revenir à une version précédente en cas de problème en
production, il suffit de déplacer l'alias :
`client.set_registered_model_alias("classifieur-vins", "champion", 1)`. Tout service qui charge
`models:/classifieur-vins@champion` utilisera cette version à son prochain chargement, sans
modification de code ni nouvelle image.

## Partie 3 — API REST et Docker (TP 5)

**Livrable 1** : `api/main.py`, `tests/test_api.py` (4 tests verts), `api/Dockerfile` (dans le dépôt).
```
$ pytest tests/ -v
tests/test_api.py::test_prediction_valide PASSED
tests/test_api.py::test_vin_connu_bien_classe PASSED
tests/test_api.py::test_entree_incomplete_refusee PASSED
tests/test_api.py::test_health PASSED
4 passed
```

**Livrable 2 — prédiction réussie (image Docker réelle, `docker build -f api/Dockerfile`)** :
```
$ curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" \
       -d '{"features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]}'
{"prediction":0,"confiance":0.94,"version_modele":"1"}
```
(ce vin est le premier du jeu Wine, classe 0 attendue — confirmé.)

[CAPTURE:tp-mlops-swagger.png|Documentation Swagger de l'API de classification (http://localhost:8001/docs)]

[CAPTURE:tp-mlops-terminal.png|Terminal réel : prédiction curl + détection de dérive (lot normal et lot dérivé) + porte de qualité]

**Livrable 3 — supervision (conteneur réellement arrêté puis redémarré)** :
```
22:54:09 OK
22:54:11 OK
22:54:13 ALERTE : /health a répondu None (échec n° 1)   <- docker stop api-vins
22:54:19 ALERTE : /health a répondu None (échec n° 2)
22:54:21 ALERTE : /health a répondu None (échec n° 3)
22:54:23 RÉTABLI après 3 échec(s)                        <- docker start api-vins
22:54:23 OK
```

**Réponses aux questions**

1. `docker images api-vins:1.0` indique **751 Mo** réels, principalement à cause des bibliothèques
   scientifiques (numpy, scipy, scikit-learn, pandas : plusieurs centaines de Mo au total) et de
   l'image Python de base, alors que le modèle sérialisé (une forêt de 50 arbres de profondeur 3,
   `modeles/modele_final.pkl`) ne pèse que **73 Ko**.
2. Si l'image est reconstruite avec une version de scikit-learn différente de celle utilisée à
   l'entraînement (1.5.2), le chargement émet un `InconsistentVersionWarning`, et selon les
   changements internes entre versions, le modèle peut refuser de se charger ou donner des
   résultats légèrement différents. C'est précisément pour cela que `requirements-api.txt` fige la
   même version que `requirements.txt` à l'entraînement.

## Partie 4 — Dérive des données (data drift)

**Livrable 1 — rapports réels** :
```
$ python src/surveiller.py data/production_normale.csv
(top features par PSI, toutes < 0.25)   -> Aucune dérive significative.    code 0

$ python src/surveiller.py data/production_derive.csv
   feature    psi    ks    p_value
   alcohol    2.482  0.476 2.9e-15   <- dérive forte
   color_intensity 0.786 0.353 1.8e-08  <- dérive forte
ALERTE : dérive détectée sur ['alcohol', 'color_intensity'] -> déclencher le ré-entraînement
code sortie: 2
```

**Livrable 2 — Réponses aux questions**

1. `proline` varie naturellement entre ~280 et ~1680 (écart-type ≈ 315 dans ce run) ; le bruit
   ajouté (écart-type 30) est faible devant cette dispersion naturelle, donc la distribution change
   à peine (PSI proche de 0,05 ici) : une dérive n'est significative que rapportée à la variabilité
   propre de la feature.
2. Le lot « normal » est un échantillon de 120 vins tiré au hasard : il ne reproduit jamais
   exactement la distribution de référence (fluctuations d'échantillonnage), d'où un PSI non nul
   mais faible (≈ 0,02–0,04 observé ici). Un seuil à 0 déclencherait des alertes en permanence ; le
   seuil usuel de 0,25 absorbe ce bruit normal tout en détectant les dérives réelles comme celles
   observées sur `alcohol` (PSI = 2,48) et `color_intensity` (PSI = 0,79).
3. Pour vérifier qu'une dérive dégrade réellement le modèle, il faut attendre que les vraies
   étiquettes du lot de production soient disponibles, puis mesurer l'accuracy du modèle sur ce lot
   et la comparer à celle du jeu de test de référence. `alcohol` et `color_intensity` étant parmi
   les features les plus discriminantes du jeu Wine, une baisse nette de l'accuracy serait attendue
   sur les classes qu'elles séparent le mieux.

## Partie 5 — Pipeline CI/CD/CT

**Livrable 1** : `.github/workflows/ct.yml`, `src/evaluer.py`, `metriques_champion.json` (dans le dépôt).

**Livrable 2 — trois exécutions réelles de `ct.yml` sur GitHub Actions**

Avant ces exécutions, le pipeline ne pouvait pas tourner en CI : `dvc repro` échouait
(`ImportError: _DIR_MARK`, incompatibilité `dvc==3.56.0` / `pathspec`) et le workflow écoutait
`main` alors que le dépôt était sur `master`, donc aucun push ne le déclenchait. Après correction
(`pathspec==0.12.1` ajouté, branche renommée en `main`, `metriques_champion.json` mis à jour avec
les vraies métriques du modèle en production) :

1. **Run accepté** — [52167454720](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52167454720)
   (capture 5a) : les deux jobs `entrainer-evaluer` et `livrer` passent au vert.
2. **Run refusé** — [52167850634](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52167850634)
   (capture 5b) : `params.yaml` poussé avec `max_depth: [1]` (méthode de l'énoncé, grille
   volontairement appauvrie). Log de l'étape « Porte de qualité » :
   ```
   cv_mean nouveau = 0.972 | champion = 0.986
   REFUS : moins bon que le champion, il reste en production
   ##[error]Process completed with exit code 1.
   ```
   Le job `entrainer-evaluer` échoue et le job `livrer` est ignoré (`needs: entrainer-evaluer`).
3. **Retour au vert** — [52168021430](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52168021430)
   (capture 5c) : `max_depth` remis à `[3, 6, 10]`, les deux jobs repassent au vert.

Avec l'ancien champion (`cv_mean = 0.972`, valeur d'exemple de l'énoncé), `max_depth: [1]` seul
n'aurait pas suffi à provoquer un refus : la porte de qualité aurait comparé un modèle à peu près
équivalent (0.972 ≈ 0.972) et aurait pu l'accepter. C'est précisément parce que
`metriques_champion.json` a été corrigé à `cv_mean = 0.9862` (le vrai modèle en production, et non
l'exemple de l'énoncé) que la dégradation à `0.972` est désormais correctement détectée et refusée
(`0.972 < 0.986 − 0.005`).

**Livrable 3 — Réponses aux questions**

4. Avec `cv_mean = 0.972` (modèle dégradé via `max_depth: [1]`), `src/evaluer.py` se termine avec
   un message de refus car `0.972 < champion(0.986) − 0.005`. Le job `entrainer-evaluer` de `ct.yml`
   échoue (code de sortie non nul, voir run 52167850634), le job `livrer` ne s'exécute pas
   (`needs: entrainer-evaluer`), et le champion actuel reste en production. GitHub Actions notifie
   l'auteur du commit par courriel.
5. Deux entraînements sur des données presque identiques produisent des scores qui fluctuent
   légèrement (aléa de la validation croisée, ordre des données). Sans tolérance, un modèle
   strictement équivalent au champion pourrait être refusé à cause de ce bruit ; avec une tolérance
   trop large, on accepterait au contraire de vraies régressions. 0,005 est un compromis raisonnable
   pour ce TP.
6. Pour un vrai projet : un serveur MLflow partagé entre l'équipe (`MLFLOW_TRACKING_URI` en secret)
   avec promotion par alias plutôt qu'un fichier `metriques_champion.json` committé ; des données de
   production récentes tirées d'un remote DVC distant (S3/GCS) plutôt qu'un dossier local ;
   l'évaluation du nouveau modèle sur un jeu de référence figé et si possible par sous-groupe
   (éviter les régressions cachées sur une sous-population) ; un déploiement canary sur Kubernetes
   avec retour arrière automatique en cas d'erreurs ; un monitoring planifié (Airflow ou équivalent)
   qui appelle `repository_dispatch` dès qu'une dérive significative est détectée en production.

## Note d'implémentation (versions)

`sqlalchemy` a dû être explicitement figé à `2.0.36` dans `requirements.txt` : la dernière version
majeure (2.1.x), installée par défaut comme dépendance transitive, retire un symbole interne
(`FallbackAsyncAdaptedQueuePool`) dont dépend le backend SQL de MLflow 2.17.2, ce qui provoque une
`ImportError` au démarrage.

Le pipeline n'était en réalité pas reproductible tel quel : sur une installation neuve, `dvc==3.56.0`
est incompatible avec les versions récentes de `pathspec` (1.x), qui ont retiré le symbole interne
`_DIR_MARK` que DVC importe encore — `dvc repro` échoue alors avec une `ImportError`. C'est ce qui
faisait échouer les cinq exécutions planifiées de `ct.yml` (code 255) avant correction. Il a fallu
figer `pathspec==0.12.1` pour que le pipeline tourne réellement en CI. C'est un cas réel de ce que
rappelle le cours : « figer les versions » n'est pas qu'une bonne pratique abstraite, c'est ce qui
permet ici de rendre le pipeline reproductible malgré des dépendances transitives cassées en amont.
