import numpy as np
import pandas as pd

from actuariat import backtest, prime_empirique
from meteo_data import get_rainfall


# ==========================================
# 1. PARAMETRES
# ==========================================

params = {
    "CA": 1000,
    "Cf": 300,
    "pl_bar": 10.0,
    "ville": "Nice"
}

fenetres = [5, 10, 14, 15, 20, 25, 30]

annees = range(2010, 2025)

N_HIST = 30


# ==========================================
# 2. RECUPERATION DES DONNEES
# ==========================================

print("Téléchargement des données météorologiques...")

df = get_rainfall(
    params["ville"],
    "1980-01-01",
    "2024-12-31"
)

df = df.sort_values("date")


# ==========================================
# 3. BACKTESTING
# ==========================================

resultats = []

for annee in annees:

    debut = pd.Timestamp(annee, 1, 1)

    historique = df[
        (df["date"] < debut) &
        (df["date"] >= debut - pd.DateOffset(years=N_HIST))
    ]

    pluie_annee = df[
        df["date"].dt.year == annee
    ]

    # Vérifier que l'année est complète
    jours_attendus = 366 if debut.is_leap_year else 365

    if len(pluie_annee) != jours_attendus:
        print(f"Année {annee} ignorée : données incomplètes")
        continue

    for h in fenetres:

        # Fonction de tarification avec fenêtre h
        def tarif(p, histo, fenetre=h):
            return prime_empirique(
                p,
                histo,
                fenetre=fenetre
            )

        resultat = backtest(
            params,
            annee,
            historique=historique,
            pluie_annee=pluie_annee,
            price_fn=tarif
        )

        resultats.append({
            "annee": annee,
            "fenetre": h,
            "prime": resultat["P"],
            "indemnites": resultat["pertes_evitees"],
            "gain_net": resultat["gain_assurance"]
        })


# ==========================================
# 4. ANALYSE DES RESULTATS
# ==========================================

df_resultats = pd.DataFrame(resultats)

df_resultats["erreur"] = (
    df_resultats["prime"] - df_resultats["indemnites"]
)

resume = df_resultats.groupby("fenetre").agg(

    prime_moyenne=("prime", "mean"),

    MAE=("erreur",
         lambda x: np.mean(np.abs(x))),

    RMSE=("erreur",
          lambda x: np.sqrt(np.mean(x**2))),

    biais=("erreur", "mean")

)

print("\n========== RESULTATS BACKTESTING ==========")

print(resume.round(2))


# ==========================================
# 5. EXPORT CSV
# ==========================================

df_resultats.to_csv(
    "resultats_backtesting.csv",
    index=False
)

resume.to_csv(
    "resume_backtesting.csv"
)

print("\nRésultats sauvegardés !")