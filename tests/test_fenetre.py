import pandas as pd
from actuariat import choisir_fenetre

params = {
    "CA": 1000,
    "Cf": 300,
    "pl_bar": 10.0
}

villes = ["Nice", "Brest", "Lyon"]

fenetres = (5, 10, 14, 15, 20, 25, 30)

resultats = {}

for ville in villes:
    resultats[ville] = choisir_fenetre(
        ville,
        params,
        fenetres=fenetres,
        annees=range(1990, 2025),
        n_hist=30
    )

df = pd.DataFrame(resultats)

print("Erreur quadratique moyenne :")
print(df.round(2))

print("\nMeilleure fenêtre par ville :")
print(df.idxmin())