# Taiwanese Bankruptcy Prediction – Pipeline MLOps

Pipeline de prédiction du risque de faillite d’entreprises taïwanaises. Les données sont préparées avec `scripts/prepare_data.py`, les modèles sont entraînés et suivis dans MLflow, puis Airflow orchestre les étapes jusqu’à l’enregistrement du modèle retenu.

## Données

Le jeu contient 6 819 entreprises et 95 indicateurs financiers. La cible `Bankrupt?` identifie les faillites.

## Préparation des données (`scripts/prepare_data.py`)

Première tâche du DAG `bankruptcy_pipeline` (`prepare_data`). Elle lit le jeu de données brut *Taiwanese Bankruptcy Prediction*, vérifie sa qualité, puis écrit une version « propre » utilisée par l'étape d'entraînement.

### Utilisation

```bash
python scripts/prepare_data.py --raw data/taiwan_bankruptcy.csv --out data/bankruptcy_clean.csv
```

| Argument | Valeur par défaut | Rôle |
|----------|-------------------|------|
| `--raw`  | `data/taiwan_bankruptcy.csv` | Fichier CSV brut en entrée |
| `--out`  | `data/bankruptcy_clean.csv`  | Fichier CSV préparé en sortie |

Dans Airflow, le fichier d'entrée vient du paramètre `raw_file` du DAG et la sortie est le chemin `CLEAN` défini dans `dags/bankruptcy_pipeline.py`.

### Contrôles de qualité

Le script s'arrête avec une erreur (et la tâche Airflow échoue) si l'un de ces contrôles échoue :

1. **Colonne cible présente** : la colonne `Bankrupt?` doit exister.
2. **Aucune valeur manquante** dans tout le jeu de données.
3. **Cible binaire** : `Bankrupt?` ne prend que les valeurs `0` (pas de faillite) ou `1` (faillite).

Les données ne sont pas transformées : ces contrôles servent de garde-fou avant l'entraînement, pour qu'un lot de données corrompu ne produise pas de modèle.


## Métrique

Les performances sont suivies avec cinq métriques complémentaires. L’**accuracy** mesure la part totale de prédictions correctes; avec seulement 3,2 % de faillites, elle peut toutefois être élevée même si le modèle manque la plupart des cas positifs. La **precision** indique quelle proportion des entreprises signalées comme faillites l’est réellement, tandis que le **recall** mesure la proportion des faillites effectivement détectées. Le **F1** résume l’équilibre entre precision et recall. Enfin, l’**AUC** mesure la capacité à classer les entreprises en faillite devant les autres, sans dépendre d’un seuil de décision précis.

Le recall est privilégié, car une faillite non détectée constitue le risque principal pour cet usage. La precision reste importante pour limiter les fausses alertes; les résultats doivent donc être lus comme un compromis entre détection des faillites et fiabilité des alertes.

## Résultats MLflow

Deux réglages de régression logistique ont été comparés sur le même découpage des données : sans pondération des classes (`none`) et avec pondération (`balanced`).

| Réglage | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| `logreg-none` | 0,963 | 0,364 | 0,182 | 0,242 | 0,889 |
| `logreg-balanced` | 0,875 | 0,166 | 0,712 | 0,269 | 0,883 |

La pondération `balanced` fait passer le recall d’environ 18 % à 71 % : davantage de faillites sont donc repérées. Cette hausse s’accompagne d’une precision plus faible (17 % contre 36 %), donc d’un plus grand nombre de fausses alertes, ainsi que d’une accuracy plus basse (88 % contre 96 %). Le F1 progresse légèrement (0,269 contre 0,242), alors que les AUC restent proches (0,883 et 0,889). Au vu de la priorité donnée à la détection des faillites, le réglage `logreg-balanced` est retenu pour le DAG, en acceptant ce compromis sur les fausses alertes.

Les valeurs sont arrondies à trois décimales. L’expérience contient d’autres runs; le tableau reprend les deux essais comparés ci-dessus.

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
