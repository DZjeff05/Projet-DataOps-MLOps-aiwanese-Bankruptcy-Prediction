"""simulate_batch.py - Fabrique un « nouveau lot » d'entreprises pour la démonstration du monitoring.

  --mode normal : 3 000 entreprises tirées au hasard dans le fichier d'origine (pas de dérive)
  --mode crise  : même tirage, puis une crise économique simulée :
                  rentabilité (ROA, marges) en baisse, endettement en hausse,
                  et les entreprises les plus endettées font beaucoup plus souvent faillite.
Le fichier produit a le même format brut que l'original : il passe donc par
prepare_data.py comme un vrai fichier reçu du fournisseur.
"""
import argparse

import numpy as np
import pandas as pd

TARGET = "Bankrupt?"

# Noms exacts des colonnes du fichier d'origine (ils commencent par une espace)
RENTABILITE = [" ROA(C) before interest and depreciation before interest",
               " ROA(A) before interest and % after tax",
               " ROA(B) before interest and depreciation after tax",
               " Net Income to Total Assets"]
DETTE = " Debt ratio %"
FONDS_PROPRES = " Net worth/Assets"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/taiwan_bankruptcy.csv")
    parser.add_argument("--mode", default="normal", choices=["normal", "crise"])
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.out or f"data/lot_{args.mode}.csv"

    raw = pd.read_csv(args.raw)
    lot = raw.sample(n=3_000, random_state=7).reset_index(drop=True)

    if args.mode == "crise":
        rng = np.random.default_rng(7)
        # Les ratios du jeu sont normalisés entre 0 et 1 : on reste dans cet intervalle
        lot[RENTABILITE] = (lot[RENTABILITE] * 0.92).clip(0, 1)      # rentabilité -8 %
        lot[DETTE] = (lot[DETTE] * 1.25).clip(0, 1)                    # endettement +25 %
        lot[FONDS_PROPRES] = 1 - lot[DETTE]                            # bilan cohérent
        fragiles = lot[DETTE] > lot[DETTE].quantile(0.8)               # 20 % les plus endettées
        lot.loc[fragiles & (rng.random(len(lot)) < 0.25), TARGET] = 1

    lot.to_csv(out, index=False)
    print(f"{len(lot)} entreprises, taux de faillite = {lot[TARGET].mean():.1%} -> {out}")


if __name__ == "__main__":
    main()
