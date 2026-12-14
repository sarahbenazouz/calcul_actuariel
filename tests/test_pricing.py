"""
Tests du module pricing.py (lois de probabilité) et de son intégration dans actuariat.py.

Tous HORS-LIGNE : pluies synthétiques de loi connue, aucun appel réseau.

Lancement (depuis la racine du dépôt) :
    pytest tests/test_pricing.py -v
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import pricing  # noqa: E402
from actuariat import (  # noqa: E402
    MODELES, backtest, comparer_modeles, indemnite, libelle_modele, prime_commerciale,
    prime_empirique, prime_pure, resume_comparaison, seuil,
)

BASE = {"CA": 1000, "Cf": 300, "pl_bar": 10, "ville": "Nice"}
DEBUT = date(1998, 1, 1)


# ─── Données de test ─────────────────────────────────────────────────────────
def pluie_synthetique(loi, annees=60, p=0.3, graine=0, arrondi=False, debut="1900-01-01"):
    """Pluie journalière : sec avec la probabilité 1-p, sinon tirage de la loi (p constant)."""
    dates = pd.date_range(debut, periods=int(annees * 365.25), freq="D", unit="ns")
    rng = np.random.default_rng(graine)
    if loi == "exponentielle":
        x = rng.exponential(5.0, len(dates))
    elif loi == "gamma":
        x = rng.gamma(0.7, 8.0, len(dates))
    elif loi == "lognormale":
        x = rng.lognormal(1.0, 1.0, len(dates))
    x = np.maximum(x, 0.05)
    if arrondi:
        x = np.maximum(np.round(x, 1), 0.1)
    x = np.where(rng.random(len(dates)) < p, x, 0.0)
    return pd.DataFrame({"date": dates, "precip_mm": x})


@pytest.fixture(scope="module")
def histo_exp():
    return pluie_synthetique("exponentielle")


@pytest.fixture(scope="module")
def histo_gamma():
    return pluie_synthetique("gamma", graine=1)


@pytest.fixture(scope="module")
def histo_logn():
    return pluie_synthetique("lognormale", graine=2)


@pytest.fixture(scope="module")
def pluie_20_ans():
    return pluie_synthetique("gamma", annees=45, graine=4, arrondi=True, debut="1970-01-01")


@pytest.fixture(scope="module")
def histo_court():
    """30 ans, pluies arrondies à 0,1 mm : proche de l'usage réel."""
    return pluie_synthetique("gamma", annees=30, graine=3, arrondi=True, debut="1968-01-01")


def avec_debut(params=BASE, **kw):
    return {**params, "date_souscription": DEBUT, **kw}


# ═══ 1. Formules fermées de l'indemnité attendue ════════════════════════════
class TestFormulesFermees:
    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_formule_fermee_egale_integration_numerique(self, histo_court, loi):
        aj = pricing.ajuster_loi(histo_court, loi, 15)
        e = pricing.esperance_journaliere(BASE, aj)
        s, pl = seuil(BASE), BASE["pl_bar"]
        for j in (10, 120, 250):
            f = {
                "exponentielle": lambda t: stats.expon.pdf(t, scale=aj["mu"][j]),
                "gamma": lambda t: stats.gamma.pdf(t, aj["a"][j], scale=aj["theta"][j]),
                "lognormale": lambda t: stats.lognorm.pdf(t, aj["sigma"][j], scale=np.exp(aj["m"][j])),
            }[loi]
            tranche = integrate.quad(lambda t: float(indemnite(t, BASE)) * f(t), s, pl)[0]
            plafond = BASE["Cf"] * integrate.quad(f, pl, np.inf)[0]
            assert e[j] == pytest.approx(aj["p"][j] * (tranche + plafond), rel=1e-6)

    def test_exponentielle_formule_analytique(self, histo_exp):
        """E[I] = p k μ (e^{-s/μ} - e^{-pl/μ}) : la prime égale exactement la formule appliquée à (p̂, μ̂)."""
        k, s, pl = BASE["CA"] / BASE["pl_bar"], seuil(BASE), BASE["pl_bar"]
        aj = pricing.ajuster_loi(histo_exp, "exponentielle", 182)
        p_hat, mu_hat = aj["p"].mean(), aj["mu"].mean()      # saison plate : constantes à peu près
        prime = pricing.prime_exponentielle(avec_debut(), histo_exp, fenetre=182)
        attendu = 365 * p_hat * k * mu_hat * (np.exp(-s / mu_hat) - np.exp(-pl / mu_hat))
        assert prime == pytest.approx(attendu, rel=1e-3)

    def test_exponentielle_converge_vers_la_vraie_valeur(self):
        """Sur un très grand échantillon (500 ans), l'estimateur tombe sur la valeur théorique (μ = 5, p = 0,3)."""
        h = pluie_synthetique("exponentielle", annees=500, graine=5, debut="1700-01-01")   # reste dans 1677-2262 (dates en ns)
        k, s, pl, mu = BASE["CA"] / BASE["pl_bar"], seuil(BASE), BASE["pl_bar"], 5.0
        vrai = 365 * 0.3 * k * mu * (np.exp(-s / mu) - np.exp(-pl / mu))
        assert pricing.prime_exponentielle(avec_debut(), h, fenetre=182) == pytest.approx(vrai, rel=0.03)

    @pytest.mark.parametrize("loi,histo", [("exponentielle", "histo_exp"), ("gamma", "histo_gamma"),
                                           ("lognormale", "histo_logn")])
    def test_loi_vraie_prime_proche_de_l_empirique(self, request, loi, histo):
        """Quand les données suivent la loi, prime paramétrique et prime empirique coïncident."""
        h = request.getfixturevalue(histo)
        par = pricing.prime_loi(avec_debut(), h, loi, fenetre=182)
        emp = prime_empirique(avec_debut(), h, fenetre=182)
        assert par == pytest.approx(emp, rel=0.04)

    def test_ce_qui_depasse_le_pivot_n_influence_pas_la_prime(self):
        """Deux jeux de pluies identiques jusqu'au pivot, extrêmes différents : même prime empirique."""
        h = pluie_synthetique("gamma", annees=20, graine=5)
        h2 = h.copy()
        h2.loc[h2["precip_mm"] > 10, "precip_mm"] *= 7
        assert prime_empirique(avec_debut(), h, fenetre=15) == pytest.approx(
            prime_empirique(avec_debut(), h2, fenetre=15))


# ═══ 2. Ajustement ═══════════════════════════════════════════════════════════
class TestAjustement:
    def test_forme_gamma_retrouvee(self, histo_gamma):
        aj = pricing.ajuster_loi(histo_gamma, "gamma", 182)
        assert aj["a"].mean() == pytest.approx(0.7, rel=0.05)
        assert aj["theta"].mean() == pytest.approx(8.0, rel=0.06)

    def test_parametres_lognormale_retrouves(self, histo_logn):
        aj = pricing.ajuster_loi(histo_logn, "lognormale", 182)
        assert aj["m"].mean() == pytest.approx(1.0, abs=0.03)
        assert aj["sigma"].mean() == pytest.approx(1.0, abs=0.03)

    def test_probabilite_de_pluie_retrouvee(self, histo_gamma):
        assert pricing.ajuster_loi(histo_gamma, "exponentielle", 182)["p"].mean() == pytest.approx(0.3, abs=0.01)

    def test_saisonnalite_suivie(self):
        dates = pd.date_range("1970-01-01", "1999-12-31")
        doy = dates.day_of_year.to_numpy()
        rng = np.random.default_rng(0)
        p = np.where((doy > 150) & (doy < 250), 0.05, 0.5)       # été sec
        x = np.where(rng.random(len(dates)) < p, rng.exponential(5, len(dates)) + 0.1, 0.0)
        aj = pricing.ajuster_loi(pd.DataFrame({"date": dates, "precip_mm": x}), "exponentielle", 10)
        assert aj["p"][200] < 0.1 < 0.4 < aj["p"][20]

    def test_repli_si_trop_peu_de_jours_pluvieux(self):
        """Peu de jours pluvieux : la gamma retombe sur la forme 1 (= exponentielle) sans NaN."""
        dates = pd.date_range("1990-01-01", "1999-12-31")
        x = np.zeros(len(dates))
        x[[100, 500, 900]] = [4.0, 9.0, 15.0]
        h = pd.DataFrame({"date": dates, "precip_mm": x})
        for loi in pricing.LOIS:
            aj = pricing.ajuster_loi(h, loi, 3)
            assert all(np.isfinite(v).all() for k, v in aj.items() if isinstance(v, np.ndarray))
            assert np.isfinite(pricing.esperance_journaliere(BASE, aj)).all()
        aj = pricing.ajuster_loi(h, "gamma", 3)
        assert aj["a"][pd.Timestamp("1990-04-11").day_of_year - 1] == pytest.approx(1.0)

    def test_aucun_jour_pluvieux_prime_nulle(self):
        h = pluie_synthetique("gamma", annees=10, p=0.0)
        for loi in pricing.LOIS:
            assert pricing.prime_loi(avec_debut(), h, loi) == 0.0

    def test_pluie_identique_chaque_jour_pas_de_nan(self):
        """Variance nulle (gamma/lognormale dégénérées) : bornes de sécurité, pas de NaN/inf."""
        dates = pd.date_range("1990-01-01", "2009-12-31")
        h = pd.DataFrame({"date": dates, "precip_mm": np.full(len(dates), 8.0)})
        for loi in pricing.LOIS:
            assert np.isfinite(pricing.prime_loi(avec_debut(), h, loi, fenetre=15))

    def test_nan_ignores(self, histo_court):
        h = histo_court.copy()
        h.loc[h.index[::7], "precip_mm"] = np.nan
        for loi in pricing.LOIS:
            assert np.isfinite(pricing.prime_loi(avec_debut(), h, loi))


# ═══ 3. Cas limites de la prime (mêmes garanties que la prime empirique) ═════
class TestPrimeCasLimites:
    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_prime_entre_0_et_365_cf(self, histo_court, loi):
        prime = pricing.prime_loi(avec_debut(), histo_court, loi)
        assert 0 <= prime <= 365 * BASE["Cf"]

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_cf_zero_prime_nulle(self, histo_court, loi):
        assert pricing.prime_loi(avec_debut(Cf=0), histo_court, loi) == 0.0

    @pytest.mark.parametrize("loi", ["gamma", "lognormale"])
    def test_historique_toujours_diluvien_prime_maximale(self, loi):
        dates = pd.date_range("1990-01-01", "2009-12-31")
        h = pd.DataFrame({"date": dates, "precip_mm": rng_fixe(len(dates), 200.0, 400.0)})
        assert pricing.prime_loi(avec_debut(), h, loi) == pytest.approx(365 * BASE["Cf"], rel=1e-3)

    def test_exponentielle_historique_diluvien_limite_connue(self):
        """
        Limite du modèle exponentiel (à connaître) : il n'a qu'un paramètre. Sur un historique
        « toujours 200-400 mm » il ajuste μ ≈ 300 mm et garde ~3 % de probabilité d'une pluie
        inférieure au pivot : la prime est un peu SOUS le maximum, alors que l'empirique l'atteint.
        """
        dates = pd.date_range("1990-01-01", "2009-12-31")
        h = pd.DataFrame({"date": dates, "precip_mm": rng_fixe(len(dates), 200.0, 400.0)})
        prime = pricing.prime_loi(avec_debut(), h, "exponentielle")
        assert 0.95 * 365 * BASE["Cf"] < prime < 365 * BASE["Cf"]
        assert prime_empirique(avec_debut(), h) == pytest.approx(365 * BASE["Cf"])

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_la_prime_decroit_avec_le_pivot(self, histo_court, loi):
        primes = [pricing.prime_loi(avec_debut(pl_bar=pl), histo_court, loi) for pl in (4, 8, 16, 32)]
        assert primes == sorted(primes, reverse=True)

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_la_prime_croit_avec_cf(self, histo_court, loi):
        primes = [pricing.prime_loi(avec_debut(Cf=cf), histo_court, loi) for cf in (100, 300, 600)]
        assert primes == sorted(primes)

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_n_jours_proportionnel_en_saison_plate(self, histo_gamma, loi):
        """Saison plate (fenêtre 182) : la prime sur 30 jours est ~ 30/365 de la prime annuelle."""
        annuelle = pricing.prime_loi(avec_debut(), histo_gamma, loi, fenetre=182)
        mois = pricing.prime_loi(avec_debut(), histo_gamma, loi, fenetre=182, n_jours=30)
        assert mois == pytest.approx(annuelle * 30 / 365, rel=1e-6)

    def test_validations(self, histo_court):
        with pytest.raises(ValueError, match="loi doit valoir"):
            pricing.prime_loi(avec_debut(), histo_court, "weibull")
        with pytest.raises(ValueError, match="fenetre"):
            pricing.prime_loi(avec_debut(), histo_court, "gamma", fenetre=200)
        with pytest.raises(ValueError, match="Historique vide"):
            pricing.prime_loi(avec_debut(), histo_court.iloc[0:0], "gamma")
        with pytest.raises(ValueError, match="CA > Cf"):
            pricing.prime_loi(avec_debut(CA=300), histo_court, "gamma")
        with pytest.raises(ValueError, match="au moins 1 jour"):
            pricing.prime_loi(avec_debut(), histo_court, "gamma", n_jours=0)

    def test_annee_bissextile_et_29_fevrier(self, histo_court):
        for debut in (date(2000, 2, 28), date(2001, 12, 31), date(2000, 12, 31)):
            assert np.isfinite(pricing.prime_loi({**BASE, "date_souscription": debut}, histo_court, "gamma"))


def rng_fixe(n, lo, hi):
    return np.random.default_rng(0).uniform(lo, hi, n)


# ═══ 4. Intégration dans actuariat.py ════════════════════════════════════════
class TestIntegration:
    def test_empirique_par_defaut_inchange(self, histo_court):
        p = avec_debut()
        assert prime_pure(p, histo_court) == pytest.approx(prime_empirique(p, histo_court))

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_le_modele_choisi_est_utilise(self, histo_court, loi):
        p = avec_debut(modele=loi)
        assert prime_pure(p, histo_court) == pytest.approx(pricing.prime_loi(p, histo_court, loi))
        assert prime_pure(p, histo_court, n_jours=60) == pytest.approx(
            pricing.prime_loi(p, histo_court, loi, n_jours=60))

    def test_modele_inconnu_refuse(self, histo_court):
        with pytest.raises(ValueError, match="modele doit valoir"):
            prime_pure(avec_debut(modele="poisson"), histo_court)

    @pytest.mark.parametrize("loi", pricing.LOIS)
    def test_chargement_et_frais_s_appliquent_aux_lois(self, histo_court, loi):
        d = prime_commerciale(avec_debut(modele=loi, theta=0.1, frais_gestion=0.1), histo_court)
        assert d["modele"] == loi
        assert d["prime_commerciale"] == pytest.approx(d["prime_pure"] * 1.1 / 0.9)

    def test_sigma_par_simulation(self, histo_court):
        p = avec_debut(modele="gamma", methode_chargement="ecart_type", theta=0.5,
                       frais_gestion=0.0, sigma_source="simulation")
        d = prime_commerciale(p, histo_court)
        assert d["ecart_type"] > 0 and d["n_annees_ecart_type"] > 1000
        assert d["chargement_securite"] == pytest.approx(0.5 * d["ecart_type"])
        # reproductible (graine fixe)
        assert prime_commerciale(p, histo_court)["ecart_type"] == d["ecart_type"]

    def test_sigma_source_invalide(self, histo_court):
        p = avec_debut(modele="gamma", methode_chargement="ecart_type", theta=0.5, sigma_source="devin")
        with pytest.raises(ValueError, match="sigma_source"):
            prime_commerciale(p, histo_court)

    def test_backtest_avec_une_loi_garantit_r_ass_positif(self, histo_court):
        pluie = pluie_synthetique("gamma", annees=1, graine=9, arrondi=True, debut="1998-01-01").head(365)
        r = backtest(avec_debut(modele="gamma"), 1998, historique=histo_court, pluie_annee=pluie)
        assert (r["jours"]["R_ass"] >= -1e-9).all()
        assert r["P"] == pytest.approx(pricing.prime_loi(avec_debut(), histo_court, "gamma"))

    def test_pas_de_biais_la_prime_ignore_l_annee_analysee(self, histo_court):
        """Même historique antérieur, pluies de l'année très différentes : même prime a priori."""
        sec = pluie_synthetique("gamma", annees=1, p=0.0, debut="1998-01-01").head(365)
        deluge = sec.assign(precip_mm=60.0)
        p = avec_debut(modele="lognormale")
        assert backtest(p, 1998, historique=histo_court, pluie_annee=sec)["P"] == pytest.approx(
            backtest(p, 1998, historique=histo_court, pluie_annee=deluge)["P"])

    def test_libelle_modele(self):
        assert "empirique" in libelle_modele({})
        assert "gamma" in libelle_modele({"modele": "gamma", "fenetre": 20})
        assert "20" in libelle_modele({"modele": "gamma", "fenetre": 20})

    def test_devis_pdf_avec_un_modele(self, histo_court):
        from devis import make_quote_pdf
        p = avec_debut(modele="gamma", theta=0.1, frais_gestion=0.1, pays="FR")
        d = prime_commerciale(p, histo_court)
        pdf = make_quote_pdf(p, d["prime_commerciale"], n_annees=30, detail=d, methode=libelle_modele(p))
        assert pdf[:4] == b"%PDF"


# ═══ 5. Comparaison de modèles et distribution de la charge ══════════════════
class TestComparaison:
    def test_comparer_modeles_structure(self, pluie_20_ans):
        df = comparer_modeles(BASE, range(2005, 2012), pluie=pluie_20_ans)
        assert set(df["modele"]) == set(MODELES)
        assert len(df) == 7 * len(MODELES)
        assert np.allclose(df["erreur"], df["prime"] - df["indemnites"])
        res = resume_comparaison(df)
        assert list(res.columns) >= ["MAE", "RMSE", "biais", "loss_ratio", "mse_jour"]
        assert (res["RMSE"] >= res["MAE"] - 1e-9).all()
        assert (res["n_annees"] == 7).all()

    def test_pas_de_fuite_futur(self, pluie_20_ans):
        """Modifier l'année analysée ne change pas sa prime."""
        modif = pluie_20_ans.copy()
        modif.loc[modif["date"].dt.year == 2008, "precip_mm"] = 80.0
        a = comparer_modeles(BASE, [2008], pluie=pluie_20_ans)
        b = comparer_modeles(BASE, [2008], pluie=modif)
        assert np.allclose(a["prime"], b["prime"])
        assert not np.allclose(a["indemnites"], b["indemnites"])

    def test_annee_incomplete_sautee(self, pluie_20_ans):
        incomplet = pluie_20_ans[~((pluie_20_ans["date"].dt.year == 2007)
                                   & (pluie_20_ans["date"].dt.month == 3))]
        df = comparer_modeles(BASE, [2006, 2007, 2008], pluie=incomplet)
        assert sorted(df["annee"].unique()) == [2006, 2008]

    def test_comparer_lois_la_vraie_loi_gagne(self, histo_gamma):
        cmp = pricing.comparer_lois(histo_gamma, BASE, 182)
        ll = cmp["log_vraisemblance"]
        assert ll["Gamma"] > ll["Lognormale"]
        assert ll["Gamma"] >= ll["Exponentielle"]       # l'exponentielle est un cas particulier de la gamma
        assert cmp["AIC"].idxmin() == "Gamma"
        assert cmp["KS"].idxmin() == "Gamma"
        assert "Empirique (référence)" in cmp.index

    def test_comparer_lois_exponentielle_suffit_si_donnees_exponentielles(self, histo_exp):
        cmp = pricing.comparer_lois(histo_exp, None, 182)
        assert cmp["BIC"].idxmin() == "Exponentielle"       # la pénalité écarte les modèles à 2 paramètres

    def test_comparer_lois_sans_pluie(self):
        h = pluie_synthetique("gamma", annees=3, p=0.0)
        with pytest.raises(ValueError, match="Aucun jour pluvieux"):
            pricing.comparer_lois(h)


class TestSimulation:
    @pytest.mark.parametrize("loi", pricing.LOIS)
    @pytest.mark.parametrize("occurrence", ["independante", "markov"])
    def test_moyenne_simulee_egale_prime_pure(self, histo_court, loi, occurrence):
        S = pricing.simuler_indemnites(avec_debut(), histo_court, loi, n_sim=3000,
                                       occurrence=occurrence, graine=1)
        prime = pricing.prime_loi(avec_debut(), histo_court, loi)
        assert S.mean() == pytest.approx(prime, abs=4 * S.std() / np.sqrt(len(S)) + 0.01 * prime)

    def test_charge_bornee_et_reproductible(self, histo_court):
        a = pricing.simuler_indemnites(avec_debut(), histo_court, "gamma", n_sim=500, graine=3)
        b = pricing.simuler_indemnites(avec_debut(), histo_court, "gamma", n_sim=500, graine=3)
        assert np.array_equal(a, b)
        assert (a >= 0).all() and (a <= 365 * BASE["Cf"] + 1e-6).all()

    def test_la_dependance_entre_jours_augmente_la_dispersion(self):
        """Pluie persistante (chaîne de Markov) : σ(S) plus grand que sous l'hypothèse d'indépendance."""
        rng = np.random.default_rng(0)
        n = 30 * 365
        dates = pd.date_range("1970-01-01", periods=n)
        humide = np.zeros(n, bool)
        for i in range(1, n):
            humide[i] = rng.random() < (0.8 if humide[i - 1] else 0.12)       # p ≈ 0,38 ; séries longues
        x = np.where(humide, rng.exponential(6, n) + 0.1, 0.0)
        h = pd.DataFrame({"date": dates, "precip_mm": x})
        ind = pricing.simuler_indemnites(avec_debut(), h, "exponentielle", n_sim=3000, occurrence="independante", graine=0)
        mar = pricing.simuler_indemnites(avec_debut(), h, "exponentielle", n_sim=3000, occurrence="markov", graine=0)
        assert mar.mean() == pytest.approx(ind.mean(), rel=0.05)
        assert mar.std() > 1.2 * ind.std()

    def test_validations(self, histo_court):
        with pytest.raises(ValueError, match="occurrence"):
            pricing.simuler_indemnites(avec_debut(), histo_court, "gamma", occurrence="x")
        with pytest.raises(ValueError, match="n_sim"):
            pricing.simuler_indemnites(avec_debut(), histo_court, "gamma", n_sim=0)

    def test_resume_distribution(self):
        S = np.arange(1, 1001, dtype=float)
        r = pricing.resume_distribution(S, prime=900.5)
        assert r["moyenne"] == pytest.approx(500.5)
        assert r["quantiles"][0.5] == pytest.approx(500.5)
        assert r["tvar_99"] >= r["quantiles"][0.99]
        assert r["proba_depassement_prime"] == pytest.approx(0.1)
        assert pricing.resume_distribution(np.array([3.0]))["ecart_type"] == 0.0
