"""app_bankruptcy.py - Application Streamlit qui utilise le modèle 'champion' du Model Registry (bonus 2).

Lancement (depuis la racine du projet, avec un .env qui contient le token DagsHub) :
    streamlit run app_bankruptcy.py
"""
import mlflow
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from mlflow import MlflowClient

load_dotenv()  # connexion au serveur MLflow (DagsHub)

MODEL_NAME = "bankruptcy-model"
MODEL_URI = f"models:/{MODEL_NAME}@champion"
TARGET = "Bankrupt?"

# Quelques ratios lisibles à afficher (les 95 colonnes ne tiennent pas à l'écran).
# Dans le fichier UCI, les noms commencent par un espace : on les compare sans espaces.
COLONNES_AFFICHEES = [
    "ROA(A) before interest and % after tax",
    "Debt ratio %",
    "Net Income to Total Assets",
    "Current Ratio",
]


# Streamlit relance tout le script à chaque clic : sans cache, le modèle
# serait téléchargé depuis DagsHub à chaque interaction.
@st.cache_resource
def charger_modele():
    return mlflow.pyfunc.load_model(MODEL_URI)


st.title("Risque de faillite des entreprises")

# Affiche la version actuellement pointée par l'alias champion
version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
st.caption(f"Modèle utilisé : {MODEL_NAME}, version {version} (alias champion)")

model = charger_modele()

# 95 ratios financiers : un formulaire serait trop long, on charge un fichier CSV d'entreprises
fichier = st.file_uploader("Fichier d'entreprises (CSV)", type="csv")

if fichier is not None:
    entreprises = pd.read_csv(fichier)
    # Fichier écrit par pandas (prepare_data, make_example) : la 1re colonne est l'index.
    # Le fichier brut d'UCI n'en a pas : sans ce test, « Bankrupt? » deviendrait l'index.
    if entreprises.columns[0].startswith("Unnamed"):
        entreprises = entreprises.set_index(entreprises.columns[0])
        entreprises.index.name = None

    # Si le fichier contient encore la cible, on la met de côté pour comparer
    reel = entreprises.pop(TARGET) if TARGET in entreprises.columns else None

    # mêmes colonnes et même type (float) qu'à l'entraînement (signature)
    entreprises = entreprises.astype("float64")
    entreprises["prediction_faillite"] = model.predict(entreprises)
    if reel is not None:
        entreprises["faillite_reelle"] = reel

    nb_risque = int(entreprises["prediction_faillite"].sum())
    st.metric("Entreprises à risque", f"{nb_risque} / {len(entreprises)}")

    affichees = [c for c in entreprises.columns if c.strip() in COLONNES_AFFICHEES]
    resultats = ["prediction_faillite"] + (["faillite_reelle"] if reel is not None else [])
    # Résultats en premier : ils restent visibles même si le tableau est trop large
    st.dataframe(entreprises[resultats + affichees])

    st.download_button("Télécharger les prédictions (CSV)",
                       entreprises.to_csv(), file_name="predictions_faillite.csv",
                       mime="text/csv")
