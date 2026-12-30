# Groupes 28
- 1812 H-F NOMENJANAHARY Turamgabriela
- 1731 H-F ANDRIANIAINA Fehizoro Zaka François
- 1781 H-F RAZAFINDRASATA Nico Philibert Papin
- 1769 H-F TOMBOZARA Jerry
- 1815 H-F RAZAFIMAMPIANDRA Fy Nachariah
- 1788 H-F RAKOTOMALALA Mirana Nancy

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Détection de fraude bancaire — Pipeline MLOps complet

Projet final d'Intelligence Artificielle (M1 IG, ENI) : conception, entraînement, versionnement, déploiement et supervision d'un modèle de Machine Learning détectant les transactions bancaires frauduleuses.

## Liens

- API déployée (Swagger UI) : https://fraud-detection-api-sj4a.onrender.com/docs
- Rapport de monitoring (data drift) : https://fraud-detection-api-sj4a.onrender.com/monitoring/drift-report
- Interface de contrôle (frontend, bonus) : https://fraud-guard-xugz.onrender.com/
- Code du frontend : https://github.com/Thuram234/fraud-detection-webapp.git

Note : L'hébergement gratuit de Render met le service en veille après une période d'inactivité : le premier appel peut prendre environ une minute.

## Présentation

Le modèle prend en entrée les caractéristiques d'une transaction et retourne une probabilité de fraude. Il est exposé par une API REST (FastAPI), empaqueté dans une image Docker, déployé en continu depuis GitHub et surveillé avec Evidently AI.

## Architecture

Schéma du pipeline : docs/architecture.png

1. Entraînement
   Outils : Google Colab, scikit-learn, MLflow
   Rôle  : Exploration, rééquilibrage (SMOTE), entraînement, comparaison des modèles

2. Code
   Outils : FastAPI, joblib
   Rôle  : Modèle sérialisé (model.pkl) exposé par une API

3. CI/CD
   Outils : GitHub, GitHub Actions
   Rôle  : Installation, test d'import et build Docker à chaque push sur main

4. Build
   Outils : Docker
   Rôle  : Image reproductible de l'API

5. Deploy
   Outils : Render
   Rôle  : Déploiement continu (Web Service Docker)

6. Monitor
   Outils : Evidently AI
   Rôle  : Détection de dérive des données à partir des prédictions réellement reçues

Choix assumé — DVC non utilisé : le dataset Kaggle est public et figé. Sa reproductibilité est assurée par un téléchargement automatisé via l'API Kaggle, et le dossier data/ est exclu de Git.

## Dataset

Credit Card Fraud Detection (Kaggle) : https://www.kaggle.com/mlg-ulb/creditcardfraud
284 807 transactions, dont 492 fraudes (0,173 %). 
Les variables V1 à V28 sont issues d'une PCA (anonymisation par la banque d'origine) ; seules Time et Amount sont lisibles.

## Modélisation

- Séparation 80/20 stratifiée (random_state=42) : 227 845 transactions d'entraînement, 56 962 de test.
- SMOTE appliqué uniquement sur le jeu d'entraînement (classes équilibrées : 227 451 / 227 451). Le jeu de test garde la distribution réelle.
- Métriques adaptées au déséquilibre : precision, recall, F1, ROC-AUC et surtout AUC-PR (l'accuracy serait trompeuse).

Résultats comparatifs :

- Logistic Regression
  Precision : 0,119 | Recall : 0,898 | F1 : 0,210 | ROC-AUC : 0,976 | PR-AUC : 0,734

- Random Forest (100 arbres) — retenu
  Precision : 0,827 | Recall : 0,827 | F1 : 0,827 | ROC-AUC : 0,964 | PR-AUC : 0,874

La régression logistique détecte plus de fraudes mais génère énormément de fausses alertes (precision de 11,9 %). Le Random Forest offre un bien meilleur compromis, confirmé par l'AUC-PR. Les runs sont tracés dans MLflow.

## API

- GET /
  Vérification de l'état de l'API

- POST /predict
  Reçoit les 30 variables d'une transaction (Time, V1…V28, Amount) et retourne fraud_probability, is_fraud, risk_level

- GET /monitoring/status
  Nombre de transactions enregistrées dans l'historique

- GET /monitoring/drift-report
  Rapport HTML Evidently : transactions reçues comparées aux données d'entraînement (data/reference_data.csv)

Règles de décision : is_fraud = probabilité > 0,5 ; risk_level = high (> 0,7), medium (> 0,3), sinon low. Les entrées sont validées par Pydantic (une donnée invalide renvoie une erreur 422).

Le moyen le plus simple de tester l'API est la Swagger UI (/docs).

## Monitoring

Chaque appel à /predict est enregistré dans un fichier CSV. La route /monitoring/drift-report compare ces transactions à un échantillon de référence issu de l'entraînement et signale les variables en dérive (data drift). Le mécanisme a été validé en simulant une dérive artificielle (montants multipliés par 3 et décalage de V17) : Evidently a détecté exactement ces 2 colonnes sur 30.

## Lancer le projet

En local (Python) :
  git clone https://github.com/Thuram234/fraud-detection-mlops.git
  cd fraud-detection-mlops
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  uvicorn main:app --reload --port 8000

Puis ouvrir http://localhost:8000/docs.

Avec Docker :
  docker build -t fraud-detection-api .
  docker run -d -p 8000:8000 --name fraud-api-container fraud-detection-api

## Reproduire l'entraînement

Le notebook 01_exploration_fraud.ipynb se lance dans Google Colab. Il télécharge le dataset via l'API Kaggle ; les jetons (Kaggle, GitHub) doivent être stockés dans les Secrets de Colab et ne sont jamais versionnés.

## Structure du dépôt

.
├── main.py                      # API FastAPI (prédiction + monitoring)
├── requirements.txt             # Dépendances de l'API
├── Dockerfile                   # Image de l'API
├── .dockerignore
├── models/model.pkl             # Random Forest entraîné
├── data/reference_data.csv      # Échantillon de référence pour Evidently
├── 01_exploration_fraud.ipynb   # EDA, SMOTE, entraînement, MLflow
├── docs/architecture.png        # Schéma du pipeline
└── .github/workflows/ci.yml     # Intégration continue (GitHub Actions)

## Limites et choix assumés

- Les variables V1…V28 sont anonymisées par PCA : la transformation d'origine n'étant pas publiée, il est impossible de reconstruire une couche de feature engineering à partir de données brutes. Dans une vraie banque, cette transformation serait sauvegardée et réappliquée à chaque transaction.
- L'interface web de démonstration utilise de vraies transactions du jeu de test (jamais vues à l'entraînement), sélectionnées à l'avance. Seul le modèle détermine le résultat affiché.
- Le seuil de décision (0,5) est standard mais arbitraire ; il pourrait être ajusté selon le coût métier d'une fausse alerte par rapport à une fraude manquée.