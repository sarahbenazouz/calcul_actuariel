''' =======Comparaison de la précision des deux modèles===========



import numpy as np
import pandas as pd

from actuariat import backtest, prime_empirique
from meteo_data import get_rainfall

# À adapter selon le nom du module et de la fonction
# si jamais il y aura prime exponentielle.
from pricing import prime_exponentielle


PARAMS = {
    "CA": 1000,
    "Cf": 300,
    "pl_bar": 10,
    "ville": "Nice"
}

FENETRES = [5, 10, 15, 20, 30]

ANNEES = range(2010, 2025)
N_HIST = 30


# 1. Fonctions de tarification

def prix_empirique(params, historique):
    return prime_empirique(
        params,
        historique,
        fenetre=params["fenetre"]
    )


def prix_exponentiel(params, historique):
    return prime_exponentielle(params, historique)


# 2. Récupération des données une seule fois

df = get_rainfall(
    PARAMS["ville"],
    "1980-01-01",
    "2024-12-31"
)


# 3. Backtesting

resultats = []

for annee in ANNEES:

    debut = pd.Timestamp(annee, 1, 1)

    historique = df[
        (df["date"] >= debut - pd.DateOffset(years=N_HIST)) &
        (df["date"] < debut)
    ]

    pluie_annee = df[
        df["date"].dt.year == annee
    ]

    # Modèle empirique : plusieurs fenêtres
    for fenetre in FENETRES:

        params = {
            **PARAMS,
            "fenetre": fenetre
        }

        r = backtest(
            params,
            annee,
            historique=historique,
            pluie_annee=pluie_annee,
            price_fn=prix_empirique
        )

        resultats.append({
            "annee": annee,
            "modele": "Empirique",
            "parametre": fenetre,
            "prime": r["P"],
            "indemnites": r["pertes_evitees"]
        })

    # Modèle exponentiel
    r = backtest(
        PARAMS,
        annee,
        historique=historique,
        pluie_annee=pluie_annee,
        price_fn=prix_exponentiel
    )

    resultats.append({
        "annee": annee,
        "modele": "Exponentiel",
        "parametre": None,
        "prime": r["P"],
        "indemnites": r["pertes_evitees"]
    })


df_resultats = pd.DataFrame(resultats)

# 4. Calcul des erreurs

df_resultats["erreur"] = (
    df_resultats["prime"] - df_resultats["indemnites"]
)

print(df_resultats)

resume = df_resultats.groupby(
    ["modele", "parametre"],
    dropna=False
).agg(
    MAE=("erreur", lambda x: np.mean(np.abs(x))),
    RMSE=("erreur", lambda x: np.sqrt(np.mean(x**2))),
    biais=("erreur", "mean")
)

print("\nComparaison des modèles :")
print(resume.round(2))

# 5. Rentabilité

df_resultats["gain_net"] = (
    df_resultats["indemnites"] - df_resultats["prime"]
)

rentabilite = df_resultats.groupby(
    ["modele", "parametre"],
    dropna=False
).agg(
    prime_moyenne=("prime", "mean"),
    indemnites_moyennes=("indemnites", "mean"),
    gain_moyen=("gain_net", "mean"),
    annees_favorables=(
        "gain_net",
        lambda x: (x > 0).mean() * 100
    )
)

# Loss Ratio
primes = df_resultats.groupby(
    ["modele", "parametre"],
    dropna=False
)["prime"].sum()

indemnites = df_resultats.groupby(
    ["modele", "parametre"],
    dropna=False
)["indemnites"].sum()

rentabilite["loss_ratio"] = indemnites / primes

print("\nRésultats de rentabilité :")
print(rentabilite.round(2))

'''