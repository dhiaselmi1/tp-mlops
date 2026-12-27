# TP MLOps — Classifieur de vins

![CI-CD-CT](https://github.com/dhiaselmi1/tp-mlops/actions/workflows/ct.yml/badge.svg)

Projet fil rouge des TP MLOps : classification du jeu de données Wine (178 vins, 13 mesures
chimiques, 3 cépages) avec un pipeline DVC reproductible, suivi MLflow, API de prédiction et
pipeline CI/CD/CT GitHub Actions. Le compte rendu complet (preuves, captures, réponses) est dans
[`RENDU.md`](RENDU.md).

## Lancer le projet

```bash
pip install -r requirements.txt

# Pipeline de données et entraînement (DVC)
dvc repro

# Porte de qualité (compare au champion)
python src/evaluer.py

# Suivi MLflow et registre de modèles
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
python src/enregistrer.py

# API de prédiction
docker build -t api-vins:1.0 -f api/Dockerfile .
docker run -d --name api-vins -p 8001:8000 api-vins:1.0
curl http://localhost:8001/docs
```

## Tests

```bash
pytest tests/ -v
```

## Arborescence

```
src/                       scripts du pipeline (préparer, valider, entraîner, évaluer, enregistrer,
                           superviser, surveiller, simuler_production)
api/                       API FastAPI de prédiction + Dockerfile
data/                      jeux de données (vins.csv versionné par DVC)
modeles/                   modèle entraîné (modele_final.pkl, run_id.txt)
dvc.yaml, dvc.lock         pipeline DVC reproductible
params.yaml                hyperparamètres suivis par DVC et MLflow
metriques_champion.json    métriques du modèle en production (porte de qualité)
.github/workflows/ct.yml   pipeline CI/CD/CT (entraînement, porte de qualité, livraison)
RENDU.md                   compte rendu des 5 parties du TP
```
