"""
Script (réseau requis) : compare, hors échantillon, la prime empirique et les primes par loi de
probabilité (exponentielle, gamma, lognormale) sur plusieurs années passées.

    python tests/comparaison_modeles.py [ville] [annee_debut] [annee_fin] [fenetre]
    ex. : python tests/comparaison_modeles.py Nice 1995 2024 15

Sortie : tableau récapitulatif (MAE, RMSE, biais, loss ratio, erreur journalière) + CSV
`comparaison_modeles.csv` (une ligne par année et modèle).
La prime de chaque année n'utilise que les 30 années précédentes (aucune fuite du futur).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(ville="Nice", debut=1995, fin=2024, fenetre=15):
    import pandas as pd
    from actuariat import comparer_modeles, resume_comparaison

    params = {"CA": 1000, "Cf": 300, "pl_bar": 10.0, "ville": ville}
    df = comparer_modeles(params, range(int(debut), int(fin) + 1), fenetre=int(fenetre))
    df.to_csv("comparaison_modeles.csv", index=False)
    pd.options.display.float_format = "{:,.2f}".format
    print(f"{ville} {debut}-{fin}, fenêtre ± {fenetre} j, prime pure\n")
    print(resume_comparaison(df).to_string())
    print("\nBiais = prime - indemnités ; loss_ratio = indemnités / primes ; "
          "mse_jour = erreur quadratique moyenne de E[I_t] par jour (€²).")


if __name__ == "__main__":
    main(*sys.argv[1:])
