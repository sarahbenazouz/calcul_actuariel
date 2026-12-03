import pandas as pd
from actuariat import choisir_fenetre

params = {"CA": 1000, "Cf": 300, "pl_bar": 10.0}
villes = ["Nice", "Brest", "Lyon"]

tab = pd.DataFrame({v: choisir_fenetre(v, params, fenetres=(0, 5, 15, 30, 90, 182)) for v in villes})
print(tab.round(1))
print("\nÉcart en % par rapport à 15 jours :")
print(((tab / tab.loc[15] - 1) * 100).round(2))
print("\nMeilleure fenêtre par ville :")
print(tab.idxmin())
print(tab)
