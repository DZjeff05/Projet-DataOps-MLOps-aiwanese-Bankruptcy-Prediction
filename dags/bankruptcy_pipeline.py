"""bankruptcy_pipeline.py - Projet final : pipeline MLOps sur Taiwanese Bankruptcy Prediction.

préparer -> contrôler la dérive -> entraîner -> enregistrer si meilleur

Repris du DAG du TP 3 (credit_pipeline.py), avec le contrôle de dérive (bonus) :
s'il n'y a pas de dérive, l'entraînement et l'enregistrement sont sautés (skipped).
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
REFERENCE = "data/reference.csv"      # données du dernier entraînement (écrites par register_if_better)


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
        # Bonus dérive : seuil au-delà duquel on réentraîne
        "drift_threshold": Param(0.2, type="number",
                                 description="Seuil de dérive au-delà duquel on réentraîne"),
        # Pour comparer un autre modèle sur les mêmes données (sinon : pas de dérive -> rien ne tourne)
        "force_train": Param(False, type="boolean",
                             description="Entraîner même sans dérive"),
    },
)
def bankruptcy_pipeline():

    # 1. Préparer : prepare_data.py adapté par Flávio
    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f"python scripts/prepare_data.py --raw {{{{ params.raw_file }}}} --out {CLEAN}",
        cwd=BASE,
    )

    # 2. Monitoring : s'il n'y a pas de dérive, les tâches suivantes sont sautées (skipped)
    @task.short_circuit
    def check_drift(params=None):
        from check_drift import check_drift as compute
        drift = compute(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}", params["drift_threshold"])
        if params["force_train"] and not drift:
            print("force_train activé : entraînement lancé malgré l'absence de dérive.")
        return drift or params["force_train"]

    # 3. Entraîner : train.py avec class_weight=balanced (recall 0,71 contre 0,18 sans pondération)
    train = BashOperator(
        task_id="train",
        bash_command=f"python scripts/train.py --data {CLEAN} --model {{{{ params.model }}}} --class_weight balanced",
        cwd=BASE,
    )

    # 4. Champion / challenger : register_if_better.py adapté par Rayane
    @task
    def register_if_better():
        from register_if_better import register_if_better as decide
        decide(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}")

    prepare >> check_drift() >> train >> register_if_better()


bankruptcy_pipeline()