"""
Module B – Tarification paramétrique : on ajuste une LOI DE PROBABILITÉ à la pluie.

Idée
----
La prime empirique (actuariat.prime_empirique) moyenne les indemnités réellement
observées. Ici on modélise plutôt la pluie d'un jour :

    pluie = 0                      avec la probabilité 1 - p_t   (jour sec)
    pluie ~ loi (exp, gamma, ...)  avec la probabilité p_t       (jour pluvieux)

p_t et les paramètres de la loi dépendent du jour de l'année t (saisonnalité) :
ils sont estimés sur les jours de l'historique situés à ± `fenetre` jours de t.

Formule fermée de l'indemnité attendue
--------------------------------------
L'indemnité est I(x) = min(Cf, k (x - s)+), avec k = CA/pl_bar et s = pl_bar (1 - Cf/CA).
Elle plafonne exactement au pivot (k (pl_bar - s) = Cf). C'est donc une « tranche »
[s ; pl_bar] et, pour une pluie X de fonction de survie S :

    E[I | jour pluvieux] = k * ∫_s^pl_bar S(x) dx = k * (E[X ∧ pl_bar] - E[X ∧ s])

E[X ∧ d] (espérance limitée) est connue en forme fermée :
    exponentielle(μ)    : μ (1 - e^{-d/μ})
    gamma(a, θ)         : a θ P(a+1, d/θ) + d Q(a, d/θ)
    lognormale(m, σ)    : e^{m+σ²/2} Φ((ln d - m - σ²)/σ) + d (1 - Φ((ln d - m)/σ))

Conséquence : seule la forme de la loi ENTRE s ET pl_bar compte. Ce qui se passe
au-delà du pivot (pluies extrêmes) n'a aucune influence sur la prime pure.

Ce module n'importe `actuariat` qu'à l'intérieur des fonctions (import paresseux),
car actuariat.py peut lui-même importer ce module.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy import special, stats

LOIS = ("exponentielle", "gamma", "lognormale")
NOMS_LOIS = {"exponentielle": "Exponentielle", "gamma": "Gamma", "lognormale": "Lognormale"}
NB_PARAMETRES = {"exponentielle": 1, "gamma": 2, "lognormale": 2}

FENETRE_DEFAUT = 15      # demi-largeur de la fenêtre saisonnière (jours)
MIN_HUMIDES = 5          # en dessous, une loi à 2 paramètres est trop incertaine (voir ajuster_loi)
FORME_MIN, FORME_MAX = 0.05, 500.0   # bornes du paramètre de forme de la loi gamma
SIGMA_MIN = 1e-3         # écart-type minimal du log (lognormale), évite une loi dégénérée


# ─── Utilitaires ────────────────────────────────────────────────────────────

def _verifier(params: dict) -> tuple[float, float, float]:
    from actuariat import verifier          # import paresseux
    return verifier(params)


def _controler_loi(loi: str) -> None:
    if loi not in LOIS:
        raise ValueError(f"loi doit valoir {', '.join(LOIS)} (reçu : {loi!r}).")


def _controler_fenetre(fenetre) -> int:
    fenetre = int(fenetre)
    if not 0 <= fenetre <= 182:
        raise ValueError("fenetre doit être comprise entre 0 et 182 jours.")
    return fenetre


def _lisser(a: np.ndarray, fenetre: int) -> np.ndarray:
    """Somme glissante circulaire sur ± fenetre jours (l'année est un cercle de 365 jours)."""
    noyau = np.ones(2 * fenetre + 1)
    return np.convolve(np.pad(a, fenetre, mode="wrap"), noyau, "valid")


def _jour_de_l_annee(dates) -> np.ndarray:
    """Indice 0..364 (le 31/12 d'une année bissextile est rangé avec le 30/12, comme actuariat.py)."""
    return pd.DatetimeIndex(dates).day_of_year.to_numpy().clip(max=365) - 1


def _historique_valide(historique: pd.DataFrame) -> pd.DataFrame:
    histo = historique.dropna(subset=["precip_mm"])
    if histo.empty:
        raise ValueError("Historique vide : impossible de tarifer.")
    return histo


# ─── Ajustement des lois (maximum de vraisemblance) ─────────────────────────

def _forme_gamma(s: np.ndarray) -> np.ndarray:
    """
    Paramètre de forme a du maximum de vraisemblance d'une loi gamma, avec
    s = ln(moyenne) - moyenne(ln x) >= 0. On résout ln a - ψ(a) = s :
    point de départ de Thom, puis itérations de Newton (convergence en 2-3 pas).
    """
    s = np.maximum(s, 1e-8)
    a = np.clip((1.0 + np.sqrt(1.0 + 4.0 * s / 3.0)) / (4.0 * s), FORME_MIN, FORME_MAX)
    for _ in range(6):
        f = np.log(a) - special.digamma(a) - s
        fp = 1.0 / a - special.polygamma(1, a)          # < 0 : f est décroissante
        a = np.clip(a - f / fp, FORME_MIN, FORME_MAX)
    return a


def ajuster_loi(historique: pd.DataFrame, loi: str, fenetre: int | None = None) -> dict:
    """
    Ajuste, pour chacun des 365 jours de l'année, la probabilité de pluie p et la loi
    de la pluie d'un jour pluvieux (précipitation > 0), sur les jours de l'historique
    situés à ± fenetre jours (fenêtre circulaire).

    Renvoie un dictionnaire de tableaux de longueur 365 :
        p, n_jours, n_humides, mu (pluie moyenne d'un jour pluvieux)
        + exponentielle : mu              (loi Exp de moyenne mu)
        + gamma         : a, theta        (forme, échelle)
        + lognormale    : m, sigma        (moyenne et écart-type de ln X)

    Repli : si la fenêtre contient moins de MIN_HUMIDES jours pluvieux, une loi à
    2 paramètres n'est pas estimable proprement ; on la remplace ce jour-là par la
    loi exponentielle de même moyenne (gamma de forme 1, ou lognormale de mêmes
    deux premiers moments que l'exponentielle). Sans jour pluvieux, p = 0.
    """
    _controler_loi(loi)
    fenetre = FENETRE_DEFAUT if fenetre is None else _controler_fenetre(fenetre)
    histo = _historique_valide(historique)

    x = histo["precip_mm"].to_numpy(float)
    d = _jour_de_l_annee(histo["date"])
    humide = x > 0
    xh, dh = x[humide], d[humide]
    lx = np.log(xh)

    n = _lisser(np.bincount(d, minlength=365).astype(float), fenetre)
    w = _lisser(np.bincount(dh, minlength=365).astype(float), fenetre)
    sx = _lisser(np.bincount(dh, weights=xh, minlength=365), fenetre)
    sl = _lisser(np.bincount(dh, weights=lx, minlength=365), fenetre)
    sl2 = _lisser(np.bincount(dh, weights=lx ** 2, minlength=365), fenetre)

    w1 = np.maximum(w, 1.0)
    mu = np.where(w > 0, sx / w1, 1.0)                 # valeur neutre si aucun jour pluvieux (p = 0)
    ajust = {"loi": loi, "fenetre": fenetre, "p": w / np.maximum(n, 1.0),
             "n_jours": n, "n_humides": w, "mu": mu}
    assez = w >= MIN_HUMIDES

    if loi == "gamma":
        a = _forme_gamma(np.log(mu) - sl / w1)
        a = np.where(assez, a, 1.0)
        ajust.update(a=a, theta=mu / a)
    elif loi == "lognormale":
        m = sl / w1
        sigma = np.sqrt(np.maximum(sl2 / w1 - m ** 2, 0.0))
        sigma_exp = np.sqrt(np.log(2.0))               # lognormale de moyenne mu et de variance mu²
        ajust.update(
            m=np.where(assez, m, np.log(mu) - 0.5 * sigma_exp ** 2),
            sigma=np.where(assez, np.maximum(sigma, SIGMA_MIN), sigma_exp),
        )
    return ajust


# ─── Indemnité attendue : formules fermées ──────────────────────────────────

def _esperance_limitee(ajust: dict, d: float) -> np.ndarray:
    """E[X ∧ d] pour chaque jour de l'année (X = pluie d'un jour pluvieux)."""
    loi = ajust["loi"]
    if loi == "exponentielle":
        mu = ajust["mu"]
        return mu * (1.0 - np.exp(-d / mu))
    if loi == "gamma":
        a, th = ajust["a"], ajust["theta"]
        return a * th * special.gammainc(a + 1.0, d / th) + d * special.gammaincc(a, d / th)
    m, sg = ajust["m"], ajust["sigma"]
    z = (np.log(d) - m) / sg
    return np.exp(m + 0.5 * sg ** 2) * special.ndtr(z - sg) + d * special.ndtr(-z)


def esperance_journaliere(params: dict, ajust: dict) -> np.ndarray:
    """E[I_t] pour chacun des 365 jours de l'année : p_t · k · (E[X ∧ pl_bar] - E[X ∧ s])."""
    CA, Cf, pl_bar = _verifier(params)
    s = pl_bar * (1.0 - Cf / CA)
    if Cf == 0:                                       # tranche de largeur nulle : aucune indemnité
        return np.zeros(365)
    couche = _esperance_limitee(ajust, pl_bar) - _esperance_limitee(ajust, s)
    return ajust["p"] * (CA / pl_bar) * np.maximum(couche, 0.0)


def profil_loi(params: dict, historique: pd.DataFrame, loi: str,
               fenetre: int | None = None) -> np.ndarray:
    """Indemnité journalière attendue (365 valeurs), selon la loi ajustée."""
    return esperance_journaliere(params, ajuster_loi(historique, loi, fenetre))


# ─── Primes pures ───────────────────────────────────────────────────────────

def prime_loi(params: dict, historique: pd.DataFrame, loi: str,
              debut: date | None = None, fenetre: int | None = None,
              n_jours: int | None = None) -> float:
    """
    Prime pure = somme, sur les n_jours couverts (365 par défaut), de E[I_t] calculée
    avec la loi ajustée. Même signature que actuariat.prime_empirique.
    """
    if fenetre is None:
        fenetre = params.get("fenetre", FENETRE_DEFAUT)
    fenetre = _controler_fenetre(fenetre)
    _verifier(params)
    histo = _historique_valide(historique)
    debut = pd.Timestamp(debut or params.get("date_souscription") or date.today())
    if n_jours is None:
        n_jours = params.get("n_jours", 365)
    n_jours = int(n_jours)
    if n_jours < 1:
        raise ValueError("La durée couverte doit être d'au moins 1 jour.")

    esperance = profil_loi(params, histo, loi, fenetre)
    doy = pd.date_range(debut, periods=n_jours, freq="D").day_of_year.to_numpy().clip(max=365)
    return float(esperance[doy - 1].sum())


def prime_exponentielle(params, historique, debut=None, fenetre=None, n_jours=None) -> float:
    """Prime pure avec une loi exponentielle pour la pluie des jours pluvieux."""
    return prime_loi(params, historique, "exponentielle", debut, fenetre, n_jours)


def prime_gamma(params, historique, debut=None, fenetre=None, n_jours=None) -> float:
    """Prime pure avec une loi gamma pour la pluie des jours pluvieux."""
    return prime_loi(params, historique, "gamma", debut, fenetre, n_jours)


def prime_lognormale(params, historique, debut=None, fenetre=None, n_jours=None) -> float:
    """Prime pure avec une loi lognormale pour la pluie des jours pluvieux."""
    return prime_loi(params, historique, "lognormale", debut, fenetre, n_jours)


PRIMES_LOIS = {"exponentielle": prime_exponentielle, "gamma": prime_gamma,
               "lognormale": prime_lognormale}


# ─── Qualité d'ajustement ───────────────────────────────────────────────────

def densite_loi(ajust: dict, jour: int, x: np.ndarray) -> np.ndarray:
    """Densité de la pluie d'un jour pluvieux, au jour de l'année `jour` (0..364)."""
    x = np.asarray(x, dtype=float)
    loi = ajust["loi"]
    if loi == "exponentielle":
        mu = ajust["mu"][jour]
        return np.exp(-x / mu) / mu
    if loi == "gamma":
        return stats.gamma.pdf(x, ajust["a"][jour], scale=ajust["theta"][jour])
    return stats.lognorm.pdf(x, ajust["sigma"][jour], scale=np.exp(ajust["m"][jour]))


def fonction_repartition(ajust: dict, jour: int, x: np.ndarray) -> np.ndarray:
    """Fonction de répartition de la pluie d'un jour pluvieux (x > 0), au jour `jour` (0..364)."""
    x = np.asarray(x, dtype=float)
    return _logpdf_cdf(ajust, x, np.full(x.shape, int(jour)))[1]


def _logpdf_cdf(ajust: dict, x: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    loi = ajust["loi"]
    if loi == "exponentielle":
        mu = ajust["mu"][d]
        return -np.log(mu) - x / mu, -np.expm1(-x / mu)
    if loi == "gamma":
        a, th = ajust["a"][d], ajust["theta"][d]
        return stats.gamma.logpdf(x, a, scale=th), special.gammainc(a, x / th)
    m, sg = ajust["m"][d], ajust["sigma"][d]
    z = (np.log(x) - m) / sg
    return -np.log(x) - np.log(sg) - 0.5 * np.log(2 * np.pi) - 0.5 * z ** 2, special.ndtr(z)


def comparer_lois(historique: pd.DataFrame, params: dict | None = None,
                  fenetre: int | None = None, lois=LOIS) -> pd.DataFrame:
    """
    Compare les lois sur les jours pluvieux de l'historique (ajustement saisonnier).

    Colonnes :
      log_vraisemblance : somme des log-densités (plus grand = meilleur)
      AIC, BIC          : critères pénalisés ; nb de paramètres = (paramètres de la loi)
                          × (nb de fenêtres indépendantes ≈ 365/(2f+1))
      KS                : distance de Kolmogorov-Smirnov entre les PIT et la loi uniforme
                          (plus petit = meilleur)
      prime_pure        : prime annuelle (si `params` est fourni), à comparer à « empirique »

    Ces critères mesurent l'ajustement sur TOUTES les pluies ; la prime ne dépend que de la
    tranche [s ; pivot]. Le critère décisif reste donc le backtest hors échantillon
    (actuariat.comparer_modeles). Les mesures sont calculées sur l'historique qui a servi à
    ajuster ; les pluies sont arrondies à 0,1 mm et corrélées d'un jour à l'autre : pas de p-value.
    """
    fenetre = FENETRE_DEFAUT if fenetre is None else _controler_fenetre(fenetre)
    histo = _historique_valide(historique)
    x_all = histo["precip_mm"].to_numpy(float)
    d_all = _jour_de_l_annee(histo["date"])
    humide = x_all > 0
    if not humide.any():
        raise ValueError("Aucun jour pluvieux dans l'historique : aucune loi à ajuster.")
    x, d = x_all[humide], d_all[humide]
    n_blocs = max(1.0, 365.0 / (2 * fenetre + 1))

    lignes = []
    for loi in lois:
        ajust = ajuster_loi(histo, loi, fenetre)
        logpdf, cdf = _logpdf_cdf(ajust, x, d)
        ll = float(logpdf.sum())
        k = NB_PARAMETRES[loi] * n_blocs
        ligne = {"loi": NOMS_LOIS[loi], "log_vraisemblance": ll,
                 "AIC": 2 * k - 2 * ll, "BIC": k * np.log(len(x)) - 2 * ll,
                 "KS": float(stats.kstest(np.clip(cdf, 0, 1), "uniform").statistic)}
        if params is not None:
            ligne["prime_pure"] = float(esperance_journaliere(params, ajust).sum())
        lignes.append(ligne)

    if params is not None:
        from actuariat import prime_empirique
        ref = prime_empirique(params, histo, debut=date(2001, 1, 1), fenetre=fenetre, n_jours=365)
        lignes.append({"loi": "Empirique (référence)", "prime_pure": float(ref)})
    return pd.DataFrame(lignes).set_index("loi")


# ─── Distribution de la charge annuelle S (simulation de Monte-Carlo) ───────

def _transitions(historique: pd.DataFrame, fenetre: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(pluie demain | sec aujourd'hui) et P(pluie demain | pluie aujourd'hui), saisonniers."""
    histo = historique.dropna(subset=["precip_mm"]).sort_values("date")
    dates = histo["date"].to_numpy()
    humide = histo["precip_mm"].to_numpy(float) > 0
    consecutif = np.diff(dates).astype("timedelta64[D]").astype(int) == 1
    veille, jour = humide[:-1][consecutif], humide[1:][consecutif]
    d = _jour_de_l_annee(dates[1:][consecutif])

    def lisse(masque):
        return _lisser(np.bincount(d[masque], minlength=365).astype(float), fenetre)

    apres_pluie, apres_sec = lisse(veille), lisse(~veille)
    p11 = np.where(apres_pluie > 0, lisse(veille & jour) / np.maximum(apres_pluie, 1), p)
    p01 = np.where(apres_sec > 0, lisse(~veille & jour) / np.maximum(apres_sec, 1), p)
    return p01, p11


def _tirer_pluie(ajust: dict, j: int, rng: np.random.Generator, n: int) -> np.ndarray:
    loi = ajust["loi"]
    if loi == "exponentielle":
        return rng.exponential(ajust["mu"][j], n)
    if loi == "gamma":
        return rng.gamma(ajust["a"][j], ajust["theta"][j], n)
    return rng.lognormal(ajust["m"][j], ajust["sigma"][j], n)


def simuler_indemnites(params: dict, historique: pd.DataFrame, loi: str,
                       debut: date | None = None, fenetre: int | None = None,
                       n_jours: int | None = None, n_sim: int = 5000,
                       occurrence: str = "markov", graine: int | None = None) -> np.ndarray:
    """
    Simule n_sim réalisations de la charge S = somme des indemnités sur les n_jours couverts.

    occurrence : "independante" : chaque jour est pluvieux avec la probabilité p_t, indépendamment ;
                 "markov"       : chaîne de Markov d'ordre 1 (un jour pluvieux est plus souvent suivi
                                  d'un jour pluvieux) : les séries de jours de pluie donnent une charge
                                  plus dispersée, plus réaliste.
    Le montant d'un jour pluvieux suit la loi ajustée. La moyenne de S ne dépend pas de la
    dépendance entre jours, son écart-type et ses quantiles oui.
    """
    from actuariat import indemnite
    if occurrence not in ("independante", "markov"):
        raise ValueError("occurrence doit valoir 'independante' ou 'markov'.")
    if n_sim < 1:
        raise ValueError("n_sim doit être au moins 1.")
    if fenetre is None:
        fenetre = params.get("fenetre", FENETRE_DEFAUT)
    fenetre = _controler_fenetre(fenetre)
    _verifier(params)
    histo = _historique_valide(historique)
    debut = pd.Timestamp(debut or params.get("date_souscription") or date.today())
    n_jours = int(params.get("n_jours", 365) if n_jours is None else n_jours)
    if n_jours < 1:
        raise ValueError("La durée couverte doit être d'au moins 1 jour.")

    ajust = ajuster_loi(histo, loi, fenetre)
    p = ajust["p"]
    p01, p11 = _transitions(histo, fenetre, p) if occurrence == "markov" else (p, p)
    jours = pd.date_range(debut, periods=n_jours, freq="D").day_of_year.to_numpy().clip(max=365) - 1

    rng = np.random.default_rng(graine)
    total = np.zeros(n_sim)
    pluvieux = np.zeros(n_sim, dtype=bool)
    for i, j in enumerate(jours):
        proba = p[j] if i == 0 else np.where(pluvieux, p11[j], p01[j])
        pluvieux = rng.random(n_sim) < proba
        pluie = np.where(pluvieux, _tirer_pluie(ajust, j, rng, n_sim), 0.0)
        total += indemnite(pluie, params)
    return total


def resume_distribution(S: np.ndarray, prime: float | None = None,
                        niveaux=(0.5, 0.9, 0.95, 0.99, 0.995)) -> dict:
    """Moyenne, écart-type, quantiles (VaR), TVaR 99 % de la charge simulée, et P(S > prime)."""
    S = np.asarray(S, dtype=float)
    quantiles = {float(q): float(np.quantile(S, q)) for q in niveaux}
    q99 = np.quantile(S, 0.99)
    return {
        "n_sim": len(S),
        "moyenne": float(S.mean()),
        "ecart_type": float(S.std(ddof=1)) if len(S) > 1 else 0.0,
        "quantiles": quantiles,
        "tvar_99": float(S[S >= q99].mean()),
        "proba_depassement_prime": None if prime is None else float((S > prime).mean()),
    }
