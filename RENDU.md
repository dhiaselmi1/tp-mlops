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

[CAPTURE:mlops-02-comparaison.png|Interface MLflow — expérience "vins-classification" : les 9 runs réels, colonnes n_estimators/max_depth/acc_train/acc_test/cv_mean, triés par cv_mean]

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

[CAPTURE:mlops-02-registre.png|Interface MLflow — page Models > classifieur-vins : version 1, alias @champion]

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
22:33:34 OK
22:33:44 OK
22:33:54 OK
22:34:08 ALERTE : /health a répondu None (échec n° 1)   <- docker stop api-vins (à 22:34:00)
22:34:22 ALERTE : /health a répondu None (échec n° 2)
22:34:32 RÉTABLI après 2 échec(s)                        <- docker start api-vins (à 22:34:25)
22:34:32 OK
22:34:42 OK
22:34:52 OK
22:35:02 OK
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

1. **Run accepté** — [52167454720](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52167454720) :
   les deux jobs `entrainer-evaluer` et `livrer` passent au vert.

[CAPTURE:mlops-05-run-vert.png|GitHub Actions — run 52167454720 : jobs entrainer-evaluer et livrer tous deux verts]

2. **Run refusé** — [52167850634](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52167850634) :
   `params.yaml` poussé avec `max_depth: [1]` (méthode de l'énoncé, grille volontairement appauvrie).
   Log de l'étape « Porte de qualité » :
   ```
   cv_mean nouveau = 0.972 | champion = 0.986
   REFUS : moins bon que le champion, il reste en production
   ##[error]Process completed with exit code 1.
   ```
   Le job `entrainer-evaluer` échoue et le job `livrer` est ignoré (`needs: entrainer-evaluer`).

[CAPTURE:mlops-05-run-refus.png|GitHub Actions — run 52167850634 : job entrainer-evaluer rouge, message REFUS dans le log « Porte de qualité », job livrer non exécuté]

3. **Retour au vert** — [52168021430](https://github.com/dhiaselmi1/tp-mlops/actions/runs/52168021430) :
   `max_depth` remis à `[3, 6, 10]`, les deux jobs repassent au vert.

[CAPTURE:mlops-05-retour-vert.png|GitHub Actions — run 52168021430 : retour au vert après restauration de max_depth]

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

## Annexe — fichiers de configuration

### `dvc.yaml`
```
# dvc.yaml — le pipeline reproductible du TP (dvc repro)
stages:
  preparer:
    cmd: python src/preparer.py
    deps: [src/preparer.py]
    outs: [data/vins.csv]             # désormais produit (et versionné) par cette étape
  valider:
    cmd: python src/valider.py data/vins.csv
    deps: [src/valider.py, data/vins.csv]
  entrainer:
    cmd: python src/entrainer.py
    deps: [src/entrainer.py, data/vins.csv]
    params: [entrainement]            # section de params.yaml
    outs: [modeles/modele_final.pkl]
    metrics:
      - metriques.json:
          cache: false                # petit fichier lisible, versionné par Git
```

### `params.yaml`
```
# params.yaml — hyperparamètres suivis par DVC et loggés dans MLflow
entrainement:
  n_estimators: [50, 100, 200]
  max_depth: [3, 6, 10]
  test_size: 0.2
  seed: 42
```

### `.github/workflows/ct.yml`
```
# .github/workflows/ct.yml — CI/CD/CT du modèle de classification des vins
name: CI-CD-CT modele vins
on:
  push:
    branches: [main]
    paths: ["src/**", "api/**", "params.yaml", "dvc.yaml"]   # CI : le code ou les paramètres changent
  schedule:
    - cron: "0 3 * * 1"                                        # CT planifié : chaque lundi à 3 h (UTC)
  workflow_dispatch:                                           # CT manuel (bouton Run workflow)
  repository_dispatch:
    types: [derive-detectee]                                   # CT déclenché par le monitoring (partie 4)

jobs:
  entrainer-evaluer:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -r requirements.txt
      - name: Pipeline de données et entraînement (préparer, valider, entraîner)
        run: dvc repro                                         # s'arrête si la validation échoue
      - name: Porte de qualité
        run: python src/evaluer.py                             # échoue si le modèle n'est pas assez bon
      - name: Tests de l'API avec le nouveau modèle
        run: pytest tests/ -v
      - uses: actions/upload-artifact@v4
        with:
          name: modele
          path: |
            modeles/modele_final.pkl
            metriques.json

  livrer:
    needs: entrainer-evaluer                                   # seulement si la porte est franchie
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v4
      - uses: actions/download-artifact@v4
        with:
          name: modele
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/build-push-action@v6
        with:
          context: .
          file: api/Dockerfile
          push: true
          tags: ghcr.io/${{ github.repository_owner }}/api-modele-ml:${{ github.sha }}
      # Déploiement canary : voir la partie DevOps (Kubernetes, kubectl set image)
```

### `api/Dockerfile`
```
# Image de l'API : modèle + code + bibliothèques figées (TP 5 du cours, adapté à l'arborescence)
FROM python:3.11-slim
WORKDIR /app
# 1) Dépendances d'abord : couche mise en cache tant que la liste ne change pas
COPY api/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
# 2) Le modèle entraîné et le code de l'API
COPY modeles/modele_final.pkl api/main.py ./
# 3) Exécution sans privilèges
RUN useradd --create-home appuser
USER appuser
ENV MODEL_PATH=modele_final.pkl MODEL_VERSION=1
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `api/main.py`
```
"""API de classification des vins (TP 5 du cours, complétée)."""
import logging
import os

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Ordre des 13 mesures, identique à celui de l'entraînement (noms des colonnes de data/vins.csv)
FEATURES = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
            "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
            "od280/od315_of_diluted_wines", "proline"]

VERSION_MODELE = os.getenv("MODEL_VERSION", "1")
app = FastAPI(title="API de classification - TP MLOps", version="1.0.0")
modele = joblib.load(os.getenv("MODEL_PATH", "modele_final.pkl"))   # chargé UNE fois, au démarrage
journal = logging.getLogger("uvicorn.error")


class Entree(BaseModel):
    """Corps de la requête : exactement 13 nombres (sinon FastAPI répond 422)."""

    features: list[float] = Field(min_length=13, max_length=13)


@app.post("/predict")
def predict(entree: Entree):
    donnees = pd.DataFrame([entree.features], columns=FEATURES)   # mêmes noms qu'à l'entraînement
    probabilites = modele.predict_proba(donnees)[0]
    reponse = {"prediction": int(probabilites.argmax()),           # classe 0, 1 ou 2
               "confiance": round(float(probabilites.max()), 3),   # probabilité de cette classe
               "version_modele": VERSION_MODELE}
    journal.info("prediction %s entree=%s", reponse, entree.features)   # matière pour le monitoring
    return reponse


@app.get("/health")
def health():
    """Sonde de santé : Docker, Kubernetes et le script de supervision l'interrogent."""
    return {"status": "ok"}
```

### `src/preparer.py`
```
"""Étape 1 du pipeline : produire le jeu de données de référence data/vins.csv."""
from pathlib import Path

from sklearn.datasets import load_wine

Path("data").mkdir(exist_ok=True)
vins = load_wine(as_frame=True).frame        # 178 vins, 13 mesures chimiques + la classe (0, 1, 2)
vins = vins.rename(columns={"target": "classe"})
vins.to_csv("data/vins.csv", index=False, lineterminator="\n")  # hash identique sur Windows et Linux
print(f"{len(vins)} lignes, {vins.shape[1]} colonnes écrites dans data/vins.csv")
```

### `src/valider.py`
```
"""Étape 2 : contrôle de qualité des données (séance 10). Arrête le pipeline si le lot est suspect."""
import sys

import pandas as pd

COLONNES_ATTENDUES = 14            # 13 features + la classe
SEUIL_NULLS = 0.05                 # au plus 5 % de valeurs manquantes par colonne
MIN_LIGNES = 150


def valider(chemin: str) -> list[str]:
    """Renvoie la liste des problèmes trouvés (vide si tout va bien)."""
    df = pd.read_csv(chemin)
    problemes = []
    if df.shape[1] != COLONNES_ATTENDUES:
        problemes.append(f"{df.shape[1]} colonnes au lieu de {COLONNES_ATTENDUES}")
    if len(df) < MIN_LIGNES:
        problemes.append(f"lot trop petit : {len(df)} lignes")
    taux = df.isna().mean()
    for col, t in taux[taux > SEUIL_NULLS].items():
        problemes.append(f"{col} : {t:.0%} de valeurs manquantes")
    if (df.drop(columns="classe") < 0).any().any():
        problemes.append("valeurs négatives impossibles pour des mesures chimiques")
    if not set(df["classe"].dropna().unique()) <= {0, 1, 2}:
        problemes.append("classe inconnue")
    return problemes


if __name__ == "__main__":
    erreurs = valider(sys.argv[1] if len(sys.argv) > 1 else "data/vins.csv")
    for e in erreurs:
        print("ERREUR QUALITÉ :", e)
    sys.exit(1 if erreurs else 0)     # code 1 = échec : DVC et la CI s'arrêtent ici
```

### `src/entrainer.py`
```
"""Étape 3 : entraîner 9 variantes, tout tracer dans MLflow, sauvegarder la meilleure (TP 4 du cours)."""
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

P = yaml.safe_load(open("params.yaml"))["entrainement"]
mlflow.set_tracking_uri("sqlite:///mlflow.db")     # base SQL : indispensable pour le registre
mlflow.set_experiment("vins-classification")

vins = pd.read_csv("data/vins.csv")
empreinte = hashlib.md5(open("data/vins.csv", "rb").read()).hexdigest()   # version des données
X, y = vins.drop(columns="classe"), vins["classe"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=P["test_size"],
                                           random_state=P["seed"], stratify=y)

resultats = []
for n, d in itertools.product(P["n_estimators"], P["max_depth"]):   # 3 x 3 = 9 runs
    with mlflow.start_run(run_name=f"rf-{n}-{d}") as run:
        mlflow.set_tag("donnees_md5", empreinte)
        mlflow.log_params({"n_estimators": n, "max_depth": d, "seed": P["seed"]})
        modele = RandomForestClassifier(n_estimators=n, max_depth=d, random_state=P["seed"])
        cv = cross_val_score(modele, X_tr, y_tr, cv=5).mean()      # robuste sur un petit jeu
        modele.fit(X_tr, y_tr)
        metriques = {"acc_train": modele.score(X_tr, y_tr),
                     "acc_test": modele.score(X_te, y_te),
                     "cv_mean": cv}
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(modele, "modele", input_example=X_te.head(2))
        resultats.append((cv, -n, run.info.run_id, modele, metriques, n, d))

# Meilleur : plus grande moyenne de validation croisée ; à égalité, la forêt la plus petite
cv, _, run_id, modele, metriques, n, d = max(resultats, key=lambda r: (r[0], r[1]))
Path("modeles").mkdir(exist_ok=True)
joblib.dump(modele, "modeles/modele_final.pkl")
Path("modeles/run_id.txt").write_text(run_id)
json.dump(metriques, open("metriques.json", "w"), indent=2)
print(f"Meilleur run : n_estimators={n}, max_depth={d}, accuracy test={metriques['acc_test']:.3f}")
```

### `src/evaluer.py`
```
"""Porte de qualité (séance 14) : le nouveau modèle doit dépasser un seuil absolu ET égaler le champion."""
import json
import sys

SEUIL_ABSOLU = 0.90
nouveau = json.load(open("metriques.json"))                    # produit par src/entrainer.py
champion = json.load(open("metriques_champion.json"))          # métriques du modèle en production
print(f"cv_mean nouveau = {nouveau['cv_mean']:.3f} | champion = {champion['cv_mean']:.3f}")
if nouveau["cv_mean"] < SEUIL_ABSOLU:
    sys.exit(f"REFUS : {nouveau['cv_mean']:.3f} < seuil absolu {SEUIL_ABSOLU}")
if nouveau["cv_mean"] < champion["cv_mean"] - 0.005:             # tolérance au bruit de mesure
    sys.exit("REFUS : moins bon que le champion, il reste en production")
print("ACCEPTÉ : le nouveau modèle peut être déployé")
```

### `src/enregistrer.py`
```
"""Enregistre le meilleur run dans le registre et lui donne l'alias « champion »."""
from pathlib import Path

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
run_id = Path("modeles/run_id.txt").read_text().strip()
version = mlflow.register_model(f"runs:/{run_id}/modele", "classifieur-vins")   # crée la version N
client = MlflowClient()
client.set_registered_model_alias("classifieur-vins", "champion", version.version)
client.update_model_version("classifieur-vins", version.version,
                             description="RandomForest choisi par validation croisée (TP MLOps, partie 2)")
print(f"classifieur-vins v{version.version} -> alias @champion")

# Vérification : on recharge le modèle PAR SON ALIAS, comme le fera l'API
modele = mlflow.pyfunc.load_model("models:/classifieur-vins@champion")
print("Rechargé depuis le registre :", type(modele).__name__)
```

### `src/superviser.py`
```
"""Supervision de disponibilité (étape 4 du TP 5) : /health toutes les 10 s, alerte si le code n'est pas 200."""
import time
import urllib.error
import urllib.request

URL = "http://localhost:8000/health"
INTERVALLE = 10          # secondes
echecs = 0
while True:
    try:
        with urllib.request.urlopen(URL, timeout=3) as reponse:
            code = reponse.status
    except (urllib.error.URLError, TimeoutError):
        code = None      # API injoignable (conteneur arrêté, réseau...)
    heure = time.strftime("%H:%M:%S")
    if code == 200:
        if echecs:
            print(heure, f"RÉTABLI après {echecs} échec(s)")
        echecs = 0
        print(heure, "OK")
    else:
        echecs += 1
        print(heure, f"ALERTE : /health a répondu {code} (échec n° {echecs})")
    time.sleep(INTERVALLE)
```

### `src/surveiller.py`
```
"""Compare un lot de production à la référence : PSI et test de Kolmogorov-Smirnov par feature."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SEUIL_PSI = 0.25        # > 0,25 : dérive importante (séance 13)
SEUIL_P = 0.01          # p-value du test KS


def psi(reference, production, classes=10):
    """Population Stability Index ; classes bâties sur les quantiles de la référence."""
    bornes = np.unique(np.quantile(reference, np.linspace(0, 1, classes + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    p_ref = np.histogram(reference, bornes)[0] / len(reference)
    p_prod = np.histogram(production, bornes)[0] / len(production)
    p_ref, p_prod = np.clip(p_ref, 1e-4, None), np.clip(p_prod, 1e-4, None)   # évite ln(0)
    return float(np.sum((p_prod - p_ref) * np.log(p_prod / p_ref)))


def rapport(chemin_prod: str) -> pd.DataFrame:
    ref = pd.read_csv("data/vins.csv").drop(columns="classe")
    prod = pd.read_csv(chemin_prod)
    lignes = []
    for col in ref.columns:
        stat, p = ks_2samp(ref[col], prod[col])
        lignes.append({"feature": col, "psi": round(psi(ref[col], prod[col]), 3),
                        "ks": round(stat, 3), "p_value": p})
    df = pd.DataFrame(lignes).sort_values("psi", ascending=False)
    df["derive"] = (df["psi"] > SEUIL_PSI) | (df["p_value"] < SEUIL_P)
    return df


if __name__ == "__main__":
    r = rapport(sys.argv[1])
    print(r.head(6).to_string(index=False, formatters={"p_value": "{:.1e}".format}))
    derivees = r.loc[r["derive"], "feature"].tolist()
    if derivees:
        print(f"ALERTE : dérive détectée sur {derivees} -> déclencher le ré-entraînement")
        sys.exit(2)                    # code dédié : le pipeline CT sait qu'il faut ré-entraîner
    print("Aucune dérive significative.")
```

### `src/simuler_production.py`
```
"""Fabrique un lot de « production » à partir du jeu de test, avec une dérive volontaire."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
vins = pd.read_csv("data/vins.csv").drop(columns="classe")
normal = vins.sample(120, random_state=1)                      # production sans dérive
derive = vins.sample(120, random_state=2).copy()
derive["alcohol"] += 1.2                                       # vins plus alcoolisés (millésime chaud)
derive["color_intensity"] *= 1.5                               # nouvelle méthode de vinification
derive["proline"] += rng.normal(0, 30, len(derive))            # bruit de mesure d'un nouveau capteur
normal.to_csv("data/production_normale.csv", index=False)
derive.to_csv("data/production_derive.csv", index=False)
print("Lots écrits : production_normale.csv, production_derive.csv")
```

