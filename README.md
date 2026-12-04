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

Le DAG `bankruptcy_pipeline` enchaîne la préparation des données, le contrôle de dérive, l’entraînement et l’enregistrement du modèle lorsqu’il surpasse le champion courant. L’expérience MLflow est `bankruptcy`; le modèle du Registry est `bankruptcy-model`, avec l’alias `champion`.

### Comparaison des trois modèles (champion / challenger)

Le modèle est choisi au lancement du DAG (`logreg`, `rf` ou `hgb` pour HistGradientBoosting), toujours avec `class_weight=balanced`. Résultats sur le jeu complet (6 819 entreprises, même découpage) :

| Modèle | Accuracy | Precision | Recall | F1 | AUC | Décision |
|---|---:|---:|---:|---:|---:|---|
| `logreg-balanced` | 0,875 | 0,166 | **0,712** | 0,269 | 0,883 | champion (version 1) |
| `rf-balanced` | 0,967 | 0,491 | 0,394 | 0,437 | 0,942 | le champion reste |
| `hgb-balanced` | 0,972 | 0,577 | 0,455 | 0,508 | **0,952** | le champion reste |

Les modèles à base d’arbres classent mieux les entreprises (AUC, precision, F1 plus élevés), mais avec le seuil de décision par défaut (0,5) ils repèrent moins de faillites. Comme la règle champion / challenger porte sur le recall, la régression logistique reste en service.

## Bonus : contrôle de la dérive des données (`scripts/check_drift.py`)

Le DAG enchaîne `prepare_data → check_drift → train → register_if_better`. La tâche `check_drift` compare le nouveau lot aux données du dernier entraînement (`data/reference.csv`). Pour chaque variable, elle mesure l'écart des moyennes en nombre d'écarts-types. Le `drift_score` est l'écart de la variable qui a le plus bougé.

- `drift_score` > seuil (paramètre `drift_threshold`, 0,2 par défaut) : dérive détectée, on réentraîne.
- Sinon : `train` et `register_if_better` sont sautés (*skipped*) et le champion reste en service.
- Premier passage (pas encore de référence) : on entraîne.
- Paramètre `force_train` : entraîner même sans dérive, par exemple pour comparer un autre modèle sur les mêmes données.

Chaque contrôle est enregistré dans l'expérience MLflow `bankruptcy-monitoring` (score global, score par variable, taux de faillite du lot).

### Démonstration

```bash
docker compose exec airflow-worker python scripts/simulate_batch.py --mode normal   # -> data/lot_normal.csv
docker compose exec airflow-worker python scripts/simulate_batch.py --mode crise    # -> data/lot_crise.csv
```

Déclencher ensuite le DAG avec `raw_file` = `data/lot_normal.csv`, puis `data/lot_crise.csv`. Résultats obtenus :

| Lot | Taux de faillite | drift_score | Variable qui a le plus bougé | Résultat |
|---|---:|---:|---|---|
| `lot_normal.csv` | 3,2 % | 0,038 | Inventory/Current Liability | pas de dérive : `train` et `register_if_better` sautés |
| `lot_crise.csv` | 7,8 % | 1,609 | Net Income to Total Assets | dérive : réentraînement (`hgb`, recall 0,414) ; le champion (recall 0,914 sur ce lot) reste en service |

À noter : `register_if_better` copie toujours le lot entraîné dans `data/reference.csv`, même si le champion reste. Après la démo « crise », la référence est donc le lot de crise. Pour revenir à l'état initial, relancer le DAG sur `data/taiwan_bankruptcy.csv` (dérive détectée par rapport à la crise, donc réentraînement et nouvelle référence).

## Liens

- Code : [dépôt GitHub](https://github.com/DZjeff05/Projet-DataOps-MLOps-aiwanese-Bankruptcy-Prediction)
- Expérience et modèles : [MLflow sur DagsHub](https://dagshub.com/DZjeff05/bankruptcy-mlops.mlflow)
- Vidéo de présentation : à ajouter
