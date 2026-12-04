"""prepare_data.py - Préparation du jeu de données taiwan_bankruptcy (script du TP 2, inchangé)."""
import argparse

import pandas as pd

TARGET = "Bankrupt?"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/taiwan_bankruptcy.csv")
    parser.add_argument("--out", default="data/bankruptcy_clean.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.raw)

    assert TARGET in df.columns, f"Colonne cible '{TARGET}' introuvable"
    assert df.isna().sum().sum() == 0, "Valeurs manquantes détectées"
    assert set(df[TARGET].unique()) <= {0, 1}, "La cible doit valoir 0 ou 1"

    df.to_csv(args.out)
    print(f"{df.shape[0]} lignes, {df.shape[1]} colonnes, "
          f"taux de défaut = {df[TARGET].mean():.1%} -> {args.out}")


if __name__ == "__main__":
    main()
