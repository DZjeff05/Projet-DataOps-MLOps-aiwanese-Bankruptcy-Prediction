# Taiwanese Bankruptcy Prediction – Pipeline MLOps

Pipeline de prédiction du risque de faillite d’entreprises taïwanaises. Les données sont préparées avec `scripts/prepare_data.py`, les modèles sont entraînés et suivis dans MLflow, puis Airflow orchestre les étapes jusqu’à l’enregistrement du modèle retenu.

## Données

Le jeu contient 6 819 entreprises et 95 indicateurs financiers. La cible `Bankrupt?` identifie les faillites; elles représentent environ 3,2 % des observations. Le script de préparation vérifie la présence de la cible, l’absence de valeurs manquantes et le codage binaire avant d’écrire `data/bankruptcy_clean.csv`.

## Métrique

Le recall est privilégié : manquer une entreprise qui fera faillite est particulièrement coûteux. La précision est également suivie, car un grand nombre de fausses alertes rendrait les prédictions moins utiles. Avec une cible aussi déséquilibrée, l’accuracy seule ne décrit pas correctement la qualité du modèle.

## Résultats MLflow

Deux réglages de régression logistique ont été comparés sur le même découpage des données. Dans la comparaison affichée, `logreg-none` obtient un recall de **0,71212** et une précision de **0,36364**. `logreg-balanced` obtient un recall de **0,18182** et une précision de **0,16608**. Sur ces résultats, `logreg-none` est à privilégier pour le DAG, car il détecte davantage de cas de faillite.

Les valeurs sont arrondies à cinq décimales. L’expérience contient d’autres runs; la comparaison présentée porte sur les deux réglages indiqués.

### Preuves MLflow

Runs de l’expérience :

![Expérience MLflow avec les runs](captures/05_mlflow_experience.png)

Comparaison des réglages :

![Comparaison MLflow des runs logreg](captures/06_mlflow_compare.png)

## Pipeline et modèle

Le DAG `bankruptcy_pipeline` enchaîne la préparation des données, l’entraînement et l’enregistrement du modèle lorsqu’il surpasse le champion courant. L’expérience MLflow est `bankruptcy`; le modèle du Registry est `bankruptcy-model`, avec l’alias `champion`.

## Liens

- Code : [dépôt GitHub](https://github.com/DZjeff05/Projet-DataOps-MLOps-aiwanese-Bankruptcy-Prediction)
- Expérience et modèles : [MLflow sur DagsHub](https://dagshub.com/DZjeff05/bankruptcy-mlops.mlflow)
- Vidéo de présentation : à ajouter
