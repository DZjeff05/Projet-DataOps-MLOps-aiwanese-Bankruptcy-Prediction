"""make_example.py - Fabrique un petit fichier d'entreprises pour tester l'application Streamlit.

Prend quelques entreprises saines et quelques faillites dans les données propres,
puis retire la cible (l'utilisateur métier ne la connaît pas).
"""
import argparse

import pandas as pd

TARGET = "Bankrupt?"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/bankruptcy_clean.csv")
    parser.add_argument("--out", default="data/nouvelles_entreprises.csv")
    parser.add_argument("--n_sains", type=int, default=7)
    parser.add_argument("--n_faillites", type=int, default=3)
    parser.add_argument("--keep_target", action="store_true",
                        help="garder la cible pour comparer prédiction et réalité")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.data, index_col=0)

    exemple = pd.concat([
        df[df[TARGET] == 0].sample(args.n_sains, random_state=1),
        df[df[TARGET] == 1].sample(args.n_faillites, random_state=1),
    ]).sample(frac=1, random_state=1)  # mélange

    if not args.keep_target:
        exemple = exemple.drop(columns=[TARGET])

    exemple.to_csv(args.out)
    print(f"{len(exemple)} entreprises, {exemple.shape[1]} colonnes -> {args.out}")


if __name__ == "__main__":
    main()
