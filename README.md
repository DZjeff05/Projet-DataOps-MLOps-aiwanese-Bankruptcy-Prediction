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

![Expérience MLflow avec les runs](captures/02_mlflow_dagshub.png)

Comparaison des réglages :

![Comparaison MLflow des runs logreg](captures/07_mlflow_compare.png)

## Infrastructure et orchestration (Airflow + Docker)

Tout le pipeline tourne dans des conteneurs Docker, à partir du projet du TP 3 adapté à notre jeu de données.

| Élément | Rôle |
|---|---|
| `Dockerfile` | Image Airflow 3.4.0 + MLflow 3.18.0 + scikit-learn 1.9.1 (versions figées, identiques pour tout le groupe) |
| `docker-compose.yaml` | Lance Airflow (interface web, scheduler, worker…) ; partage `dags/`, `scripts/` et `data/` avec les conteneurs |
| `.env` (non versionné) | Adresse du serveur MLflow DagsHub et identifiants, lus automatiquement par MLflow : aucun secret dans le code |
| `dags/bankruptcy_pipeline.py` | Le DAG : il ne contient aucun code de machine learning, seulement l'ordre des étapes |

### Lancer le projet

1. Copier `.env.example` en `.env` et y renseigner un token DagsHub ayant accès au dépôt `bankruptcy-mlops`.
2. Placer `taiwan_bankruptcy.csv` (le `data.csv` du jeu UCI, renommé) dans `data/`.
3. Dans un terminal ouvert dans le dossier du projet :

```bash
docker compose build
docker compose up airflow-init
docker compose up -d
```

4. Interface Airflow : http://localhost:8080 (airflow / airflow), DAG `bankruptcy_pipeline`.

### Le DAG `bankruptcy_pipeline`

`prepare_data` → `check_drift` → `train` → `register_if_better`

| Tâche | Ce qu'elle fait |
|---|---|
| `prepare_data` | Lance `prepare_data.py` sur le fichier choisi au lancement |
| `check_drift` | Compare le lot aux données de référence ; saute l'entraînement si aucune dérive n'est détectée, sauf si `force_train` est activé |
| `train` | Lance `train.py` avec le réglage retenu (`--class_weight balanced`) ; le run est enregistré dans l'expérience MLflow `bankruptcy` |
| `register_if_better` | Compare le nouveau modèle (challenger) au modèle en service (champion) **sur le même jeu de test**, et ne déplace l'alias `champion` que si le challenger a un recall **strictement** meilleur |

Paramètres modifiables dans le formulaire *Déclencher*, sans toucher au code :
- `raw_file` : le fichier à traiter (par défaut `data/taiwan_bankruptcy.csv`) ;
- `model` : l'algorithme à entraîner, dans une liste déroulante (`logreg`, `rf`, `hgb`).
- `drift_threshold` : seuil de dérive (0,2 par défaut) ;
- `force_train` : entraîner même en l'absence de dérive.

Le DAG est planifié chaque mois (`@monthly`) et peut aussi être lancé à la main.

### Champion / challenger : les lancements

| Lancement | Paramètres | Recall du challenger | Décision de `register_if_better` |
|---|---|---:|---|
| 1 (planifié) | `logreg` | 0,712 | Aucun champion : le challenger devient **`bankruptcy-model` version 1** |
| 2 (manuel) | `logreg`, mêmes paramètres | 0,712 | Champion évalué à 0,712 sur les mêmes données : **le champion reste en service** |
| Bonus 3 (manuel) | `rf` | 0,394 | Moins bon que le champion (0,712) : **le champion reste en service** |

**Pourquoi le 2ᵉ lancement ne crée pas de nouvelle version :** mêmes données, même découpage (`random_state=42`) et même algorithme donnent le même modèle, donc le même recall (0,712). La règle exige un score strictement meilleur (`>`) : un modèle équivalent ne remplace pas celui en service, ce qui évite des versions inutiles.

**Bonus 3 :** l'algorithme se choisit depuis le formulaire *Déclencher*. Le Random Forest, moins bon en recall, a été refusé automatiquement, sans intervention humaine.

L’expérience MLflow est `bankruptcy`; le modèle du Registry est `bankruptcy-model`, avec l’alias `champion`. Le modèle est choisi au lancement du DAG (`logreg`, `rf` ou `hgb` pour HistGradientBoosting), toujours avec `class_weight=balanced`. Résultats sur le jeu complet (6 819 entreprises, même découpage) :

| Modèle | Accuracy | Precision | Recall | F1 | AUC | Décision |
|---|---:|---:|---:|---:|---:|---|
| `logreg-balanced` | 0,875 | 0,166 | **0,712** | 0,269 | 0,883 | champion (version 1) |
| `rf-balanced` | 0,967 | 0,491 | 0,394 | 0,437 | 0,942 | le champion reste |
| `hgb-balanced` | 0,972 | 0,577 | 0,455 | 0,508 | **0,952** | le champion reste |

Les modèles à base d’arbres classent mieux les entreprises (AUC, precision, F1 plus élevés), mais avec le seuil de décision par défaut (0,5) ils repèrent moins de faillites. Comme la règle champion / challenger porte sur le recall, la régression logistique reste en service.

### Preuves Airflow et MLflow

| Capture | Contenu |
|---|---|
| [01](captures/01_airflow_graph.png) | Graph du DAG : 3 tâches en succès (lancement 1) |
| [02](captures/02_mlflow_dagshub.png) | Expérience `bankruptcy` sur MLflow DagsHub : les 2 runs comparés |
| [03](captures/03_airflow_log_register_is_better_lancement_1.png) | Log de `register_if_better`, lancement 1 : premier champion (version 1) |
| [04](captures/04_airflow_declencher.png) | Formulaire *Déclencher* avec les paramètres `raw_file` et `model` |
| [04b](captures/04b_airflow_log_register_is_better_lancement_2.png) | Log de `register_if_better`, lancement 2 : le champion reste en service |
| [05](captures/05_liste_modele.jpg) | Bonus 3 : liste déroulante `model` |
| [06](captures/06_mlflow_champion.png) | `bankruptcy-model` dans le Registry, alias `champion` sur la version 1 |
| [07](captures/07_mlflow_compare.png) | Comparaison des 2 runs : tableau des métriques |
| [08](captures/08_mlflow_compare.png) | Comparaison des 2 runs : graphique en coordonnées parallèles |
| [09](captures/09_mlflow_experience.png) | Tous les runs de l'expérience, y compris ceux lancés par le DAG |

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
