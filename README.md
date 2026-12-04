# TP 3 – MLflow dans Airflow (entraînement continu + monitoring)

1. Copier `.env.example` en `.env` et remplir les 3 variables MLflow (les mêmes qu'au TP 2).
2. Copier `default_of_credit_card_clients.csv` (TP 2) dans `data/`.
3. `docker compose up airflow-init` puis `docker compose up -d --build`
4. Interface Airflow : http://localhost:8080 (airflow / airflow), DAG `credit_pipeline`.

Pipeline : prepare_data -> check_drift -> train -> register_if_better
Lots de démonstration : `docker compose exec airflow-worker python scripts/simulate_batch.py --mode normal` (ou `--mode crise`)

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

### Sortie

Le fichier préparé est écrit dans `--out`, et le script affiche un résumé du lot :

```
<n> lignes, <m> colonnes, taux de défaut = <x>% -> data/bankruptcy_clean.csv
```

Le taux de défaut (proportion de `Bankrupt? = 1`) permet de repérer d'un coup d'œil un déséquilibre de classes inhabituel entre deux lots.
