"""
Script (pas un test automatique) : meilleure fenêtre saisonnière par ville.

Plusieurs fenêtres saisonnières ont été testées manuellement afin de comparer leurs performances
et d'identifier celle qui minimise l'erreur pour chaque ville.

Il télécharge les pluies sur Internet (Open-Meteo) : il ne doit pas être exécuté à l'import,
sinon `pytest tests/` plante hors connexion. Lancement manuel :

    python tests/test_fenetre.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import pandas as pd
    from actuariat import choisir_fenetre

    params = {"CA": 1000, "Cf": 300, "pl_bar": 10.0}
    villes = ["Nice", "Brest", "Lyon", "Strasbourg", "Bordeaux", "Marseille"]
    fenetres = (5, 10, 14, 15, 20, 25, 28, 29, 30, 40, 50, 60, 70, 80, 90, 100)

    resultats = {ville: choisir_fenetre(ville, params, fenetres=fenetres,
                                        annees=range(1990, 2025), n_hist=30)
                 for ville in villes}
    df = pd.DataFrame(resultats)
    print("Erreur quadratique moyenne :")
    print(df.round(2))
    print("\nMeilleure fenêtre par ville :")
    print(df.idxmin())


if __name__ == "__main__":
    main()
