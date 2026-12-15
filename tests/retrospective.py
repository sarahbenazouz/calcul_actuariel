#!/usr/bin/env python
"""
Analyse rétrospective (module C) : version script du notebook retrospective.ipynb.

Lancement (depuis la racine du dépôt ou depuis tests/) :
    python tests/retrospective.py

Les tableaux s'affichent dans le terminal. Les graphiques sont enregistrés dans
figures_retrospective/ et les images des slides (slide_*.png) à la racine du dépôt,
comme dans le notebook. Les pluies viennent d'Open-Meteo (cache local dans cache/).
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre : les figures sont enregistrées en PNG

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))   # pour importer meteo_data, pricing, ...
os.chdir(RACINE)                  # cache/ et slide_*.png à la racine du dépôt

DOSSIER_FIGURES = RACINE / "figures_retrospective"
DOSSIER_FIGURES.mkdir(exist_ok=True)
_num_figure = 0


def afficher(objet):
    """Équivalent de l'affichage d'une cellule Jupyter, dans le terminal."""
    if objet is None:
        return
    if type(objet).__name__ == "Styler":       # tableau mis en forme (%, €)
        objet = _appliquer_formats(objet)
    if isinstance(objet, str):
        print(objet)
    elif hasattr(objet, "to_string"):
        print(objet.to_string())
    else:
        print(objet)
    print()


def _appliquer_formats(styler):
    """Copie du tableau avec les formats du Styler (%, €) appliqués, cellule par cellule."""
    df = styler.data
    rendu = styler._translate(False, False)          # structure interne utilisée pour le HTML
    corps = rendu["body"]
    sortie = df.copy().astype(object)
    for i, ligne in enumerate(corps):
        cellules = [c for c in ligne if c.get("type") == "td"]
        for j, c in enumerate(cellules):
            sortie.iat[i, j] = c.get("display_value", c.get("value"))
    masque = styler.hide_index_
    if all(masque) if isinstance(masque, list) else masque:
        sortie = sortie.reset_index(drop=True)
        return sortie.to_string(index=False)
    return sortie


def montrer():
    """Remplace plt.show() : enregistre la figure courante en PNG."""
    global _num_figure
    import matplotlib.pyplot as plt
    _num_figure += 1
    chemin = DOSSIER_FIGURES / f"figure_{_num_figure:02d}.png"
    plt.gcf().savefig(chemin, dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"[figure enregistrée : {chemin.relative_to(RACINE)}]")



# # Analyse rétrospective – Module C (Département R&D)
#
# **Projet d'actuariat IMAFA 2026-2027 – Logiciel d'assurance de risque météorologique**
#
# Pour une année passée $a$, un client $i$ et un niveau de pluie pivot $\overline{pl}$, on compare :
#
# | Notation | Signification | Calcul |
# |---|---|---|
# | ${}^i_aR^{\overline{pl},nass}$ | résultat annuel du client **non assuré** | a posteriori |
# | ${}^i_aP^{\overline{pl}}$ | prime annuelle payée au 1er janvier de $a$ | **a priori** (données avant $a$ uniquement) |
# | ${}^i_aR^{\overline{pl},ass}$ | résultat annuel du client **assuré** (avant prime) | a posteriori |
# | $R^{net} = R^{ass} - P$ | résultat assuré net de prime | |
#
# Seule la récupération des pluies vient d'un autre module (`get_rainfall` du module A, `meteo_data.py`). Tous les calculs de la tâche C sont dans ce notebook.
#
# Installation : `pip install requests pandas matplotlib`



from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from meteo_data import get_rainfall   # module A : pluie journalière d'une ville

pd.options.display.float_format = "{:,.0f}".format

N_ANNEES_HISTO = 30          # profondeur de l'historique servant à tarifer
PREMIERE_ANNEE_ERA5 = 1940   # début de l'archive Open-Meteo


# ## 1. Le modèle
#
# Résultat journalier en fonction de la pluie $pl_t$ :
#
# $$R_t = \begin{cases} CA - C_f & \text{si } pl_t = 0 \\ \dfrac{\overline{pl} - pl_t}{\overline{pl}}\, CA - C_f & \text{si } 0 < pl_t < \overline{pl} \\ -C_f & \text{si } pl_t \ge \overline{pl} \end{cases}$$
#
# Le client est à perte dès que $pl_t > s$ avec le seuil $s = \overline{pl}\left(1 - \dfrac{C_f}{CA}\right)$.
#
# L'assurance verse l'indemnité qui ramène le résultat à 0 :
#
# $$I_t = \max(0, -R_t) = \min\left(C_f,\ \frac{CA}{\overline{pl}}\,(pl_t - s)^+\right)$$
#
# donc $R^{ass}_t = R_t + I_t \ge 0$ chaque jour.
#
# Les paramètres du client sont regroupés dans un dictionnaire `params` : `CA`, `Cf`, `pl_bar` (et `ville` pour la rétrospective).



def verifier(params: dict) -> tuple[float, float, float]:
    """Contrôle les paramètres du client et renvoie (CA, Cf, pl_bar)."""
    CA, Cf, pl_bar = float(params["CA"]), float(params["Cf"]), float(params["pl_bar"])
    if pl_bar <= 0:
        raise ValueError("Le pivot pl_bar doit être strictement positif.")
    if CA <= Cf:
        raise ValueError("Le sujet impose CA > Cf.")
    if Cf < 0:
        raise ValueError("Les coûts fixes doivent être positifs.")
    return CA, Cf, pl_bar


def seuil(params: dict) -> float:
    """Pluie au-delà de laquelle la journée est à perte : s = pl_bar (1 - Cf/CA)."""
    CA, Cf, pl_bar = verifier(params)
    return pl_bar * (1 - Cf / CA)


def resultat_journalier(pl, params: dict) -> np.ndarray:
    """R_t : CA - Cf si pas de pluie, f_t·CA - Cf si un peu, -Cf si pl_t >= pl_bar."""
    CA, Cf, pl_bar = verifier(params)
    pl = np.asarray(pl, dtype=float)
    f = np.clip((pl_bar - pl) / pl_bar, 0.0, 1.0)   # vaut 1 si pl = 0, 0 si pl >= pl_bar
    return f * CA - Cf


def indemnite(pl, params: dict) -> np.ndarray:
    """I_t = max(0, -R_t) : ramène le résultat du jour à 0."""
    return np.maximum(0.0, -resultat_journalier(pl, params))



params_test = {"CA": 1000, "Cf": 300, "pl_bar": 10}
pluies = np.array([0, 2, 5, 7, 8.5, 10, 30])
afficher(pd.DataFrame({
    "pluie (mm)": pluies,
    "R_t non assuré (€)": resultat_journalier(pluies, params_test),
    "indemnité I_t (€)": indemnite(pluies, params_test),
    "R_t assuré (€)": resultat_journalier(pluies, params_test) + indemnite(pluies, params_test),
}).style.format(precision=1))



pl = np.linspace(0, 15, 300)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(pl, resultat_journalier(pl, params_test), label="Non assuré", color="#c0392b")
ax.plot(pl, resultat_journalier(pl, params_test) + indemnite(pl, params_test),
        label="Assuré", color="#2e86c1", ls="--")
ax.axhline(0, color="k", lw=0.8)
ax.axvline(seuil(params_test), color="grey", ls=":", label=f"seuil s = {seuil(params_test):.1f} mm")
ax.set_xlabel("Pluie du jour (mm)"); ax.set_ylabel("Résultat journalier (€)")
ax.legend(); ax.grid(alpha=0.3)
montrer()


# ## 2. La prime
#
# La prime est la somme sur les 365 jours couverts de $E[I_t]$, estimée sur l'historique de la ville.
#
# **Prime provisoire, en attendant le module B.** Pour chaque jour couvert, $E[I_t]$ est la moyenne des indemnités historiques des jours calendaires situés à ± 15 jours (effet de saison). C'est une prime pure, sans chargement.
#
# Si le fichier `pricing.py` du module B est présent, sa fonction `price(params, historique)` est utilisée à la place.



def prime_empirique(params: dict, historique: pd.DataFrame,
                    debut: date | None = None, fenetre: int = 15) -> float:
    """Prime pure : somme sur 365 jours de la moyenne des indemnités à ± fenetre jours."""
    if not 0 <= fenetre <= 182:
        raise ValueError("fenetre doit être comprise entre 0 et 182 jours.")
    histo = historique.dropna(subset=["precip_mm"])
    if histo.empty:
        raise ValueError("Historique vide : impossible de tarifer.")
    debut = pd.Timestamp(debut or params.get("date_souscription") or date.today())
    jours_couverts = pd.date_range(debut, periods=365, freq="D")

    ind = indemnite(histo["precip_mm"].to_numpy(), params)
    doy_histo = histo["date"].dt.day_of_year.clip(upper=365).to_numpy()
    # moyenne par jour de l'année, lissée sur une fenêtre circulaire de ± fenetre jours
    somme = np.bincount(doy_histo - 1, weights=ind, minlength=365)
    compte = np.bincount(doy_histo - 1, minlength=365)
    noyau = np.ones(2 * fenetre + 1)
    somme_f = np.convolve(np.pad(somme, fenetre, mode="wrap"), noyau, "valid")
    compte_f = np.convolve(np.pad(compte, fenetre, mode="wrap"), noyau, "valid")
    esperance = somme_f / np.maximum(compte_f, 1)

    doy_couverts = jours_couverts.day_of_year.to_numpy().clip(max=365)
    return float(esperance[doy_couverts - 1].sum())


try:  # module B, s'il est présent dans le dépôt
    from pricing import price
    print("Prime : module B (pricing.price)")
except ImportError:
    price = prime_empirique
    print("Prime : méthode empirique provisoire (module B absent)")


# ## 2 bis. Chargement de sécurité et frais de gestion
#
# Le client ne paie pas la prime pure mais la **prime commerciale** :
#
# | Étape | Formule |
# |---|---|
# | Prime pure | $PP = E[S]$, $S$ = indemnités de l'année |
# | Chargement, principe de l'espérance | $C = \theta \cdot PP$ |
# | Chargement, principe de l'écart-type | $C = \alpha \cdot \sigma(S)$ |
# | Prime chargée | $PC = PP + C$ |
# | Prime commerciale | $P = PC / (1 - g)$, $g$ = frais de gestion (part de $P$) |
#
# $\sigma(S)$ est estimé sur l'historique : écart-type des indemnités totales de chaque année passée sur la même période calendaire. Avec $\theta = \alpha = 0$ et $g = 0$, on retrouve la prime pure. Mêmes formules que `prime_commerciale()` dans `actuariat.py` (application web).



def parametres_chargement(params: dict) -> tuple[str, float, float]:
    """Renvoie (methode, theta, g). Par défaut : aucun chargement (prime pure)."""
    methode = params.get("methode_chargement", "esperance")
    if methode not in ("esperance", "ecart_type"):
        raise ValueError("methode_chargement doit valoir 'esperance' ou 'ecart_type'.")
    theta, g = float(params.get("theta", 0.0)), float(params.get("frais_gestion", 0.0))
    if theta < 0:
        raise ValueError("Le chargement de sécurité doit être positif ou nul.")
    if not 0 <= g < 1:
        raise ValueError("Les frais de gestion doivent être compris entre 0 et 100 % (exclu).")
    return methode, theta, g


def ecart_type_sinistres(params: dict, historique: pd.DataFrame, n_jours: int = 365) -> tuple[float, int]:
    """σ(S) : écart-type des indemnités totales des années passées sur la même période calendaire."""
    histo = historique.dropna(subset=["precip_mm"]).sort_values("date")
    debut = pd.Timestamp(params.get("date_souscription") or date.today())
    serie = pd.Series(indemnite(histo["precip_mm"].to_numpy(), params), index=histo["date"].to_numpy())
    premier, dernier = histo["date"].min(), histo["date"].max()
    totaux = []
    for y in range(premier.year, debut.year + 1):
        d0 = debut + pd.DateOffset(years=y - debut.year)
        d1 = d0 + pd.Timedelta(days=n_jours - 1)
        if d0 >= premier and d1 <= dernier and d1 < debut:
            sel = serie[d0:d1]
            if len(sel) >= 0.9 * n_jours:
                totaux.append(sel.mean() * n_jours)
    if len(totaux) < 2:
        raise ValueError("Pas assez d'années complètes pour estimer l'écart-type.")
    return float(np.std(totaux, ddof=1)), len(totaux)


def prime_commerciale(params: dict, historique: pd.DataFrame) -> dict:
    """Détail prime pure -> chargement -> frais -> prime commerciale (€)."""
    methode, theta, g = parametres_chargement(params)
    pp = float(price(params, historique))          # prime pure (module B ou empirique)
    sigma = None
    if methode == "esperance":
        charge = theta * pp
    else:
        sigma, _ = ecart_type_sinistres(params, historique)
        charge = theta * sigma
    p = (pp + charge) / (1 - g)
    return {"prime_pure": pp, "ecart_type": sigma, "chargement_securite": charge,
            "frais_gestion": p - pp - charge, "prime_commerciale": p}


# exemple : 30 ans avant 1998, Nice
_h = get_rainfall("Nice", "1968-01-01", "1997-12-31")
_p = {"CA": 1000, "Cf": 300, "pl_bar": 10, "date_souscription": date(1998, 1, 1)}
afficher(pd.DataFrame({
    "prime pure": prime_commerciale(_p, _h),
    "θ = 10 %, g = 10 %": prime_commerciale({**_p, "theta": 0.10, "frais_gestion": 0.10}, _h),
    "α = 0,5 σ, g = 10 %": prime_commerciale({**_p, "methode_chargement": "ecart_type",
                                              "theta": 0.5, "frais_gestion": 0.10}, _h),
}).fillna(0))


# ## 3. Fonctions de la rétrospective
#
# - `backtest(params, annee)` : une année complète (1er janvier → 31 décembre).
# - `backtest_periode(params, debut, fin)` : une ligne par année, une seule requête météo.
#
# **Règle anti-biais** : la prime de l'année $a$ est calculée uniquement avec les pluies strictement antérieures au 1er janvier de $a$.



def backtest(params: dict, annee: int, n_annees_histo: int = N_ANNEES_HISTO,
             pluie_annee: pd.DataFrame | None = None,
             historique: pd.DataFrame | None = None,
             price_fn=None) -> dict:
    """
    Analyse rétrospective d'une année complète.
    pluie_annee / historique : à passer pour éviter les appels réseau.
    price_fn(params, historique) : fonction de tarification (price par défaut).
    """
    verifier(params)
    annee = int(annee)
    if annee >= date.today().year:
        raise ValueError("L'année doit être entièrement passée.")
    if annee <= PREMIERE_ANNEE_ERA5:
        raise ValueError(f"Pas d'historique avant {PREMIERE_ANNEE_ERA5}.")
    ville = params["ville"]
    debut_a, fin_a = date(annee, 1, 1), date(annee, 12, 31)

    # a priori : historique strictement avant le 1er janvier de a
    if historique is None:
        debut_h = date(max(annee - n_annees_histo, PREMIERE_ANNEE_ERA5), 1, 1)
        historique = get_rainfall(ville, debut_h, date(annee - 1, 12, 31))
    historique = historique[historique["date"] < pd.Timestamp(debut_a)]
    params_a = {**params, "date_souscription": debut_a}
    if price_fn is None:                     # prime commerciale (pure + chargement + frais)
        tarif = prime_commerciale(params_a, historique)
        prime, prime_pure = tarif["prime_commerciale"], tarif["prime_pure"]
    else:
        prime = prime_pure = float(price_fn(params_a, historique))

    # a posteriori : pluie réellement tombée pendant l'année a
    if pluie_annee is None:
        pluie_annee = get_rainfall(ville, debut_a, fin_a)
    jours = pluie_annee[["date", "precip_mm"]].copy()
    manquants = int(jours["precip_mm"].isna().sum())
    jours["precip_mm"] = jours["precip_mm"].fillna(0.0)
    jours["R_nass"] = resultat_journalier(jours["precip_mm"], params)
    jours["indemnite"] = indemnite(jours["precip_mm"], params)
    jours["R_ass"] = jours["R_nass"] + jours["indemnite"]

    R_nass = float(jours["R_nass"].sum())
    R_ass = float(jours["R_ass"].sum())
    pertes_evitees = R_ass - R_nass
    return {
        "ville": ville,
        "annee": annee,
        "params": dict(params),
        "seuil": seuil(params),
        "P": prime,
        "P_pure": prime_pure,
        "R_nass": R_nass,
        "R_ass": R_ass,
        "R_net": R_ass - prime,
        "pertes_evitees": pertes_evitees,       # = somme des indemnités versées
        "gain_assurance": pertes_evitees - prime,
        "favorable": pertes_evitees > prime,
        "jours_a_perte": int((jours["indemnite"] > 0).sum()),
        "jours_manquants": manquants,
        "annees_histo": historique["date"].dt.year.nunique(),
        "jours": jours,
    }


def resume(res: dict) -> str:
    """Texte de synthèse dans l'esprit de l'exemple du sujet."""
    e = lambda x: f"{x:,.0f} €".replace(",", " ")
    p = res["params"]
    verdict = "favorable" if res["favorable"] else "défavorable"
    return (
        f"{res['ville']} {res['annee']} | CA={e(p['CA'])}, Cf={e(p['Cf'])}, "
        f"pivot={p['pl_bar']} mm, seuil de perte={res['seuil']:.2f} mm\n"
        f"  Résultat non assuré (a posteriori)       : {e(res['R_nass'])}\n"
        f"  Prime calculée au 1er janvier (a priori) : {e(res['P'])}  "
        f"[{res['annees_histo']} années d'historique, dont prime pure {e(res['P_pure'])}]\n"
        f"  Résultat assuré avant prime              : {e(res['R_ass'])}\n"
        f"  Résultat assuré net de prime             : {e(res['R_net'])}\n"
        f"  Pertes évitées {e(res['pertes_evitees'])} sur {res['jours_a_perte']} jours "
        f"vs prime {e(res['P'])} -> s'assurer aurait été {verdict} "
        f"({e(res['gain_assurance'])})."
    )


def backtest_periode(params: dict, debut: int, fin: int,
                     n_annees_histo: int = N_ANNEES_HISTO, price_fn=None) -> pd.DataFrame:
    """Une ligne par année ; une seule requête météo pour toute la période."""
    ville = params["ville"]
    debut_h = date(max(debut - n_annees_histo, PREMIERE_ANNEE_ERA5), 1, 1)
    pluie = get_rainfall(ville, debut_h, date(fin, 12, 31))
    lignes = []
    for a in range(debut, fin + 1):
        borne_h = pd.Timestamp(max(a - n_annees_histo, PREMIERE_ANNEE_ERA5), 1, 1)
        histo = pluie[(pluie["date"] >= borne_h) & (pluie["date"] < pd.Timestamp(a, 1, 1))]
        pluie_a = pluie[pluie["date"].dt.year == a]
        res = backtest(params, a, n_annees_histo, pluie_a, histo, price_fn)
        lignes.append({k: v for k, v in res.items() if k not in ("jours", "params")})
    return pd.DataFrame(lignes)



COULEURS = {"nass": "#c0392b", "ass": "#2e86c1", "net": "#1e8449", "prime": "#7f8c8d"}


def graphique_annee(res: dict):
    """Cumul du résultat sur l'année + barres de comparaison R_nass / P / R_ass / R_net."""
    j = res["jours"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax1.plot(j["date"], j["R_nass"].cumsum(), color=COULEURS["nass"], label="Non assuré")
    ax1.plot(j["date"], j["R_ass"].cumsum(), color=COULEURS["ass"], label="Assuré (avant prime)")
    ax1.plot(j["date"], j["R_ass"].cumsum() - res["P"], color=COULEURS["net"],
             ls="--", label="Assuré, net de prime")
    jours_perte = j[j["indemnite"] > 0]
    ax1.scatter(jours_perte["date"], j["R_nass"].cumsum()[jours_perte.index],
                s=12, color=COULEURS["nass"], zorder=3, label="Jour à perte")
    ax1.set_title(f"Résultat cumulé – {res['ville']} {res['annee']}")
    ax1.set_ylabel("€")
    ax1.grid(alpha=0.3)
    ax1.legend()

    noms = ["R non assuré", "Prime P", "R assuré", "R assuré net"]
    valeurs = [res["R_nass"], res["P"], res["R_ass"], res["R_net"]]
    couleurs = [COULEURS["nass"], COULEURS["prime"], COULEURS["ass"], COULEURS["net"]]
    barres = ax2.bar(noms, valeurs, color=couleurs)
    ax2.bar_label(barres, labels=[f"{v:,.0f} €".replace(",", " ") for v in valeurs], fontsize=8)
    ax2.set_title("Favorable" if res["favorable"] else "Défavorable",
                  color=COULEURS["net"] if res["favorable"] else COULEURS["nass"])
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def graphique_periode(df: pd.DataFrame):
    """Par année : prime a priori vs pertes évitées a posteriori."""
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["P"], width=0.4, color=COULEURS["prime"], label="Prime (a priori)")
    ax.bar(x + 0.2, df["pertes_evitees"], width=0.4, color=COULEURS["ass"],
           label="Pertes évitées (a posteriori)")
    ax.set_xticks(x, df["annee"], rotation=45)
    ax.set_ylabel("€")
    taux = df["pertes_evitees"].sum() / df["P"].sum()
    ax.set_title(f"{df['ville'].iloc[0]} : prime vs indemnités, {df['annee'].min()}-{df['annee'].max()} "
                 f"(indemnités / primes = {taux:.0%})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


# ## 4. Paramètres du client et de l'analyse
#
# Modifiez cette cellule puis relancez la suite du notebook.



client = {
    "CA": 1000,       # chiffre d'affaires journalier maximum (€)
    "Cf": 300,        # coûts fixes journaliers (€)
    "pl_bar": 10,     # niveau de pluie journalier pivot (mm)
    "ville": "Nice",
    # chargement (section 2 bis) : mettre theta = 0 et frais_gestion = 0 pour la prime pure
    "methode_chargement": "esperance",   # "esperance" (θ × prime pure) ou "ecart_type" (α × σ)
    "theta": 0.10,                       # θ (ou α si methode = "ecart_type")
    "frais_gestion": 0.10,               # g, part de la prime commerciale
}
annee = 1998          # année analysée (n'importe quelle année passée, > 1940)
n_annees_histo = 30   # nombre d'années avant 'annee' utilisées pour tarifer
print(f"Seuil de perte : {seuil(client):.2f} mm")


# ## 5. Rétrospective sur l'année choisie
#
# Les pluies sont téléchargées depuis Open-Meteo (archive ERA5) par le module A. La prime est calculée **uniquement** avec les années $a - 30$ à $a - 1$.



res = backtest(client, annee, n_annees_histo=n_annees_histo)
print(resume(res))
assert (res["jours"]["R_ass"] >= -1e-9).all(), "Le résultat assuré doit être >= 0 chaque jour"



afficher(pd.Series({
    "R non assuré (a posteriori)": res["R_nass"],
    "Prime P (a priori)": res["P"],
    "R assuré avant prime": res["R_ass"],
    "R assuré net de prime": res["R_net"],
    "Pertes évitées (indemnités)": res["pertes_evitees"],
    "Gain de l'assurance (pertes évitées - P)": res["gain_assurance"],
}, name=f"{client['ville']} {annee} (€)").to_frame())



graphique_annee(res)
montrer()


# ### Détail des jours à perte



jours = res["jours"]
jours_perte = jours[jours["indemnite"] > 0]
print(f"{len(jours_perte)} jours à perte, {res['jours_manquants']} jours sans donnée")
afficher(jours_perte.style.format({"precip_mm": "{:.1f}", "R_nass": "{:,.0f}", "indemnite": "{:,.0f}", "R_ass": "{:,.0f}"}).hide(axis="index"))



mensuel = jours.groupby(jours["date"].dt.month).agg(
    pluie_mm=("precip_mm", "sum"),
    jours_a_perte=("indemnite", lambda x: (x > 0).sum()),
    indemnites=("indemnite", "sum"),
    R_nass=("R_nass", "sum"),
)
mensuel.index.name = "mois"
afficher(mensuel)


# ## 6. Rétrospective sur plusieurs années
#
# Une seule année ne suffit pas pour juger la prime : on refait le test pour chaque année d'une période, toujours avec la prime calculée a priori.



periode = backtest_periode(client, 1990, 2024, n_annees_histo=n_annees_histo)
afficher(periode[["annee", "P", "pertes_evitees", "gain_assurance", "R_nass", "R_net", "jours_a_perte", "favorable"]])



graphique_periode(periode)
montrer()



print(f"Années favorables à l'assuré : {periode['favorable'].sum()} / {len(periode)}")
print(f"Indemnités versées / primes encaissées : {periode['pertes_evitees'].sum() / periode['P'].sum():.1%}")
print(f"Gain moyen de l'assuré par an : {periode['gain_assurance'].mean():,.0f} €")
print(f"Écart-type du résultat non assuré : {periode['R_nass'].std():,.0f} €")
print(f"Écart-type du résultat assuré net : {periode['R_net'].std():,.0f} €")


# ### 6 bis. Effet du chargement sur la période
#
# Même période, même pluie : on compare la prime pure et deux primes chargées. Le ratio indemnités / primes est le *loss ratio* de l'assureur : sous 100 %, il dégage une marge.



tarifs = {
    "prime pure": {"theta": 0, "frais_gestion": 0},
    "θ = 10 %, g = 10 %": {"methode_chargement": "esperance", "theta": 0.10, "frais_gestion": 0.10},
    "α = 0,5 σ, g = 10 %": {"methode_chargement": "ecart_type", "theta": 0.5, "frais_gestion": 0.10},
}
lignes = []
for nom, charge in tarifs.items():
    df_t = backtest_periode({**client, **charge}, 1990, 2024, n_annees_histo=n_annees_histo)
    lignes.append({
        "tarif": nom,
        "prime moyenne": df_t["P"].mean(),
        "indemnités / primes": df_t["pertes_evitees"].sum() / df_t["P"].sum(),
        "années favorables": f"{int(df_t['favorable'].sum())} / {len(df_t)}",
        "gain moyen assuré": df_t["gain_assurance"].mean(),
        "écart-type R_net": df_t["R_net"].std(),
        "R_net moyen": df_t["R_net"].mean(),
    })
compar_charge = pd.DataFrame(lignes).set_index("tarif")
afficher(compar_charge.style.format({"prime moyenne": "{:,.0f} €", "indemnités / primes": "{:.1%}",
                            "gain moyen assuré": "{:+,.0f} €", "écart-type R_net": "{:,.0f} €",
                            "R_net moyen": "{:,.0f} €"}))


# ## 7. Sensibilité au niveau de pluie pivot
#
# Même client, même année : comment la prime et le gain varient avec $\overline{pl}$.



histo = get_rainfall(client["ville"], f"{annee - n_annees_histo}-01-01", f"{annee - 1}-12-31")
lignes = []
for pivot in [2, 5, 10, 15, 20, 30]:
    r = backtest({**client, "pl_bar": pivot}, annee, pluie_annee=res["jours"], historique=histo)
    lignes.append({"pivot (mm)": pivot, "seuil (mm)": r["seuil"], "P": r["P"], "pertes évitées": r["pertes_evitees"],
                   "R_nass": r["R_nass"], "R_net": r["R_net"], "favorable": r["favorable"]})
sensi = pd.DataFrame(lignes)
afficher(sensi.style.format({"seuil (mm)": "{:.1f}", "P": "{:,.0f}", "pertes évitées": "{:,.0f}", "R_nass": "{:,.0f}", "R_net": "{:,.0f}"}).hide(axis="index"))


# ## 7 bis. Sensibilité à la fenêtre saisonnière (nombre de jours)
#
# La prime estime $E[I_t]$ par la moyenne des indemnités historiques des jours situés à ± $f$ jours du jour $t$. On relance la rétrospective 1990-2024 pour plusieurs valeurs de $f$, avec la **prime pure** (sans chargement, pour isoler l'effet de la fenêtre) :
#
# - $f = 0$ : uniquement le même jour calendaire (30 observations par jour, estimation très bruitée) ;
# - $f = 182$ : toute l'année (plus aucun effet de saison, la même espérance tous les jours).
#
# Les pluies sont téléchargées une seule fois. Deux critères :
# - **indemnités / primes** sur la période : proche de 100 % si la prime est bien calibrée en moyenne ;
# - **erreur quadratique journalière** entre l'indemnité réelle et l'indemnité prévue a priori : plus elle est faible, mieux la prime suit la saison.



FENETRES = [0, 3, 7, 15, 30, 60, 182]   # demi-largeur de la fenêtre, en jours
debut_p, fin_p = 1990, 2024

# une seule requête météo pour toute l'étude
pluie_all = get_rainfall(client["ville"], f"{debut_p - n_annees_histo}-01-01", f"{fin_p}-12-31")


def esperance_journaliere(params, historique, fenetre):
    """E[I_t] pour chacun des 365 jours de l'année (même lissage que prime_empirique)."""
    histo = historique.dropna(subset=["precip_mm"])
    ind = indemnite(histo["precip_mm"].to_numpy(), params)
    doy = histo["date"].dt.day_of_year.clip(upper=365).to_numpy() - 1
    noyau = np.ones(2 * fenetre + 1)
    somme = np.convolve(np.pad(np.bincount(doy, ind, 365), fenetre, mode="wrap"), noyau, "valid")
    compte = np.convolve(np.pad(np.bincount(doy, minlength=365), fenetre, mode="wrap"), noyau, "valid")
    return somme / np.maximum(compte, 1)


lignes, par_annee = [], {}
for f in FENETRES:
    gains, primes, indem, r_net, erreurs = [], [], [], [], []
    for a in range(debut_p, fin_p + 1):
        histo_a = pluie_all[(pluie_all["date"] >= pd.Timestamp(a - n_annees_histo, 1, 1))
                            & (pluie_all["date"] < pd.Timestamp(a, 1, 1))]
        pluie_a = pluie_all[pluie_all["date"].dt.year == a]
        r = backtest(client, a, n_annees_histo, pluie_a, histo_a,
                     price_fn=lambda p, h, f=f: prime_empirique(p, h, fenetre=f))
        primes.append(r["P"]); indem.append(r["pertes_evitees"])
        gains.append(r["gain_assurance"]); r_net.append(r["R_net"])
        # précision jour par jour : indemnité réelle vs espérance a priori
        j = r["jours"]
        prevu = esperance_journaliere(client, histo_a, f)[j["date"].dt.day_of_year.clip(upper=365) - 1]
        erreurs.append(np.mean((j["indemnite"].to_numpy() - prevu) ** 2))
    par_annee[f] = gains
    lignes.append({
        "fenêtre (± jours)": f,
        "prime moyenne": np.mean(primes),
        "indemnités / primes": np.sum(indem) / np.sum(primes),
        "années favorables": int(np.sum(np.array(gains) > 0)),
        "gain moyen assuré": np.mean(gains),
        "écart-type R_net": np.std(r_net, ddof=1),
        "erreur quadratique / jour": np.mean(erreurs),
    })

sensi_fenetre = pd.DataFrame(lignes).set_index("fenêtre (± jours)")
ref = sensi_fenetre.loc[15, "erreur quadratique / jour"]
sensi_fenetre["erreur vs ± 15 j"] = sensi_fenetre["erreur quadratique / jour"] / ref - 1
afficher(sensi_fenetre.style.format({
    "prime moyenne": "{:,.0f} €", "indemnités / primes": "{:.1%}", "gain moyen assuré": "{:+,.0f} €",
    "écart-type R_net": "{:,.0f} €", "erreur quadratique / jour": "{:,.0f}", "erreur vs ± 15 j": "{:+.2%}",
}))



annees_p = np.arange(debut_p, fin_p + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2]})

ax1.plot(sensi_fenetre.index, sensi_fenetre["erreur quadratique / jour"], marker="o", color=COULEURS["ass"])
ax1.axvline(15, color=COULEURS["prime"], ls=":", label="± 15 j (défaut)")
ax1.set_xscale("symlog", linthresh=3)
ax1.set_xticks(FENETRES, FENETRES)
ax1.set_xlabel("Fenêtre (± jours)"); ax1.set_ylabel("Erreur quadratique moyenne (€²)")
ax1.set_title("Précision de E[I_t] selon la fenêtre")
ax1.grid(alpha=0.3); ax1.legend()

for f, couleur in zip([0, 15, 182], [COULEURS["nass"], COULEURS["ass"], COULEURS["prime"]]):
    ax2.plot(annees_p, par_annee[f], marker=".", color=couleur, label=f"± {f} j")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title(f"{client['ville']} : gain de l'assuré (indemnités − prime) par année")
ax2.set_ylabel("€"); ax2.grid(alpha=0.3); ax2.legend()
fig.tight_layout()
montrer()

meilleure = sensi_fenetre["erreur quadratique / jour"].idxmin()
print(f"Fenêtre la plus précise : ± {meilleure} jours")


# ## 8. Conclusion
#
# - La prime est une **prime pure** : en moyenne sur longue période, elle est proche des indemnités versées (ratio proche de 100 %). Elle est donc défavorable à l'assuré les années sèches et favorable les années pluvieuses.
# - L'intérêt de l'assurance n'est pas de gagner de l'argent en moyenne, mais de **réduire la variabilité** du résultat annuel et de garantir $R_t \ge 0$ chaque jour.
# - Avec le chargement (section 2 bis, θ = 10 % et frais de gestion 10 %), la prime 1998 passe de 9 224 € à 11 274 €. Sur 1990-2024, le ratio indemnités / primes descend de 96 % à 79 % : c'est la marge de l'assureur. L'assuré gagne moins souvent (10 années favorables sur 35 au lieu de 13), mais l'écart-type de son résultat reste réduit de 17 % : il paie pour la stabilité.
# - La fenêtre saisonnière (section 7 bis) ne change pratiquement pas la prime **annuelle** (8 593 € à ± 0 j, 8 596 € à ± 15 j, sur 1990-2024) : sur 365 jours, le lissage ne fait que déplacer l'espérance d'un jour à l'autre, le total reste le même. Elle change en revanche la précision **jour par jour** : ± 0 j suit le bruit de l'historique (+3,4 % d'erreur), ± 182 j efface la saison (+1,3 %). Entre ± 15 et ± 30 jours, l'erreur est minimale. La fenêtre comptera donc pour des contrats plus courts qu'un an.
# - La prime utilisée ici est provisoire (moyenne empirique à ± 15 jours) ; elle est remplacée automatiquement par `pricing.price` dès que le module B est ajouté au dépôt.


# ## 9. Graphiques pour la présentation
#
# Les trois graphiques des slides « Nice 1998 » et « Nice 1990-2024 ». Ils réutilisent `res` (section 5) et `periode` (section 6) : aucun nouveau calcul, aucun nouveau téléchargement. Chaque figure est aussi enregistrée en PNG à côté du notebook.



import matplotlib.dates as mdates
from matplotlib.patches import Patch

ENCRE, GRIS, GRILLE = "#2b2b2b", "#9aa3ad", "#e4e4e4"
ROUGE, VERT, BLEU = "#c0392b", "#1e8449", "#4472c4"
MOIS = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sep", "oct", "nov", "déc"]


def style_slide(ax):
    """Axes épurés, grille horizontale discrète, police lisible en projection."""
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.grid(axis="y", color=GRILLE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=16)


def euros(v):
    return f"{v:,.0f} €".replace(",", " ")


# ### 9.1 Pluie journalière de l'année : quels jours sont à perte ?
#
# Chaque barre est un jour. En rouge, les jours où la pluie dépasse le seuil $s$ : le commerçant y est à perte et reçoit une indemnité.



j = res["jours"]
s = res["seuil"]
a_perte = j["precip_mm"] > s

fig, ax = plt.subplots(figsize=(11.5, 6.2))
ax.bar(j["date"][~a_perte], j["precip_mm"][~a_perte], width=1.0, color=GRIS, label="Jour normal")
ax.bar(j["date"][a_perte], j["precip_mm"][a_perte], width=1.6, color=ROUGE,
       label=f"Jour à perte ({a_perte.sum()} jours)")
ax.axhline(s, color=ENCRE, ls="--", lw=2)
ax.text(pd.Timestamp(f"{res['annee']}-07-01"), s + 1, f"seuil s = {s:g} mm", fontsize=16, color=ENCRE)
ax.set_ylabel("Pluie du jour (mm)", fontsize=16)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: MOIS[mdates.num2date(v).month - 1]))
ax.legend(frameon=False, loc="upper left", fontsize=16)
style_slide(ax)
fig.tight_layout()
fig.savefig(f"slide_pluie_{client['ville'].lower()}_{res['annee']}.png", dpi=200, facecolor="white")
montrer()


# ### 9.2 Prime payée contre indemnités reçues
#
# La prime est fixée au 1er janvier avec les années précédentes (a priori) ; les indemnités dépendent de la pluie réellement tombée (a posteriori). L'écart est le gain (ou la perte) de l'assuré.



P, I = res["P"], res["pertes_evitees"]
ecart = I - P

fig, ax = plt.subplots(figsize=(6.2, 6.2))
barres = ax.bar(["Prime\n(a priori)", "Indemnités\n(a posteriori)"], [P, I], color=[GRIS, BLEU], width=0.6)
for b, v in zip(barres, [P, I]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02 * max(P, I), euros(v),
            ha="center", va="bottom", fontsize=20, fontweight="bold", color=ENCRE)
couleur_ecart = VERT if ecart > 0 else ROUGE
ax.annotate("", xy=(1.42, I), xytext=(1.42, P), arrowprops=dict(arrowstyle="<->", color=couleur_ecart, lw=2.5))
ax.text(1.47, (P + I) / 2, ("+" if ecart > 0 else "−") + euros(abs(ecart)),
        color=couleur_ecart, fontsize=18, fontweight="bold", va="center")
ax.set_xlim(-0.5, 2.1)
ax.set_ylim(0, 1.2 * max(P, I))
ax.set_yticks([])
ax.spines["left"].set_visible(False)
style_slide(ax)
ax.grid(False)
fig.tight_layout()
fig.savefig(f"slide_prime_vs_indemnites_{res['annee']}.png", dpi=200, facecolor="white")
montrer()


# ### 9.3 Gain de l'assuré année par année
#
# Pour chaque année : indemnités − prime. Vert : l'assurance a rapporté plus qu'elle n'a coûté ; rouge : l'inverse. Sur longue période les deux se compensent (prime pure).



n_fav = int(periode["favorable"].sum())
n_def = len(periode) - n_fav
couleurs = [VERT if g > 0 else ROUGE for g in periode["gain_assurance"]]

fig, ax = plt.subplots(figsize=(12, 6.4))
ax.bar(periode["annee"], periode["gain_assurance"], color=couleurs, width=0.75)
ax.axhline(0, color=ENCRE, lw=1.5)
if annee in set(periode["annee"]):
    g = periode.loc[periode["annee"] == annee, "gain_assurance"].iloc[0]
    ax.annotate(str(annee), xy=(annee, g), xytext=(annee, g - 1400 if g < 0 else g + 1400),
                ha="center", fontsize=16, fontweight="bold", color=ENCRE,
                arrowprops=dict(arrowstyle="-", color=ENCRE, lw=1.2))
ax.set_ylabel("Indemnités − prime (€)", fontsize=16)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+,.0f}".replace(",", " ") if v else "0"))
borne = 1.3 * periode["gain_assurance"].abs().max()
ax.set_ylim(-borne, borne)
ax.legend(handles=[Patch(color=VERT, label=f"Favorable à l'assuré : {n_fav} ans"),
                   Patch(color=ROUGE, label=f"Défavorable : {n_def} ans")],
          frameon=False, loc="upper left", fontsize=16)
style_slide(ax)
fig.tight_layout()
fig.savefig(f"slide_gain_par_annee_{int(periode['annee'].min())}_{int(periode['annee'].max())}.png",
            dpi=200, facecolor="white")
montrer()

ecart_type_nass, ecart_type_net = periode["R_nass"].std(), periode["R_net"].std()
print(f"Années favorables : {n_fav} / {len(periode)}")
print(f"Indemnités / primes : {periode['pertes_evitees'].sum() / periode['P'].sum():.0%}")
print(f"Écart-type du résultat : {euros(ecart_type_nass)} -> {euros(ecart_type_net)} "
      f"({ecart_type_net / ecart_type_nass - 1:+.0%})")
