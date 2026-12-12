import pandas as pd
import matplotlib.pyplot as plt

# Charger les résultats
df = pd.read_csv("resultats_backtesting.csv")

# 1. Comparaison des primes et indemnités
plt.figure(figsize=(10, 5))
plt.plot(df["annee"], df["prime"], marker="o", label="Prime")
plt.plot(df["annee"], df["indemnites"], marker="o", label="Indemnités")

plt.xlabel("Année")
plt.ylabel("Montant (€)")
plt.title("Backtesting du modèle empirique – Nice (2010–2024)")
plt.legend()
plt.grid()
plt.show()