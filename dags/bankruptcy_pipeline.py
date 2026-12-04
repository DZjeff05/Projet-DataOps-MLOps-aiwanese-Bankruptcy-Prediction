"""bankruptcy_pipeline.py - Projet final : pipeline MLOps sur Taiwanese Bankruptcy Prediction.

préparer -> entraîner -> enregistrer si meilleur

Repris du DAG du TP 3 (credit_pipeline.py), sans le contrôle de dérive (bonus).
Airflow orchestre (quand, dans quel ordre, relances, logs) ;
MLflow garde la mémoire (runs, métriques, modèles, alias champion).
"""
import sys
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, task

BASE = "/opt/airflow"                 # dossier du projet dans le conteneur
sys.path.insert(0, f"{BASE}/scripts")  # pour importer les fonctions des scripts

CLEAN = "data/bankruptcy_clean.csv"   # données préparées du lot en cours
REFERENCE = "data/reference.csv"      # copie écrite par register_if_better (utile au bonus dérive)


@dag(
    schedule="@monthly",              # chaque mois, un nouveau fichier d'entreprises
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["mlops", "bankruptcy"],
    # Paramètre modifiable au lancement (bouton « Déclencher » de l'interface)
    params={
        "raw_file": Param("data/taiwan_bankruptcy.csv", type="string",
                          description="Fichier brut à traiter"),
        # Bonus 3 : liste déroulante du modèle dans le formulaire « Déclencher »
        "model": Param("logreg", type="string", enum=["logreg", "rf", "hgb"],
                       description="Modèle à entraîner (challenger)"),
    },
)
def bankruptcy_pipeline():

    # 1. Préparer : prepare_data.py adapté par Flávio
    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f"python scripts/prepare_data.py --raw {{{{ params.raw_file }}}} --out {CLEAN}",
        cwd=BASE,
    )

    # 2. Entraîner : train.py avec le réglage retenu par Jeff (À CONFIRMER après les 2 runs)
    train = BashOperator(
        task_id="train",
        bash_command=f"python scripts/train.py --data {CLEAN} --model {{{{ params.model }}}} --class_weight balanced",
        cwd=BASE,
    )

    # 3. Champion / challenger : register_if_better.py adapté par Rayane
    @task
    def register_if_better():
        from register_if_better import register_if_better as decide
        decide(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}")

    prepare >> train >> register_if_better()


bankruptcy_pipeline()