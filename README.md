# 🌧️ AssurMétéo – Logiciel d'assurance de risque météorologique
**IMAFA 2026-2027 – Projet d'actuariat**

> Logiciel de tarification d'assurance météorologique pour commerçants, avec devis client et analyse rétrospective. Développé en Python + Streamlit.

---

## Description

Un commerçant perd de l'argent les jours de forte pluie (moins de clients). Ce logiciel lui permet de souscrire une assurance qui lui verse une indemnité chaque jour de pluie excessive, garantissant que son résultat journalier reste ≥ 0 €.

Le logiciel permet de :
- **Tarifer** l'assurance en fonction des paramètres du client
- **Générer un devis** imprimable (approche prospective)
- **Analyser rétrospectivement** l'impact de l'assurance sur des années passées (approche rétrospective)

---

## Structure du projet

```
calcul_actuariel/
├── app.py                 # Interface Streamlit (point d'entrée)
├── actuariat.py           # Formules, prime pure/commerciale, backtests, comparaison de modèles
├── pricing.py             # Lois de probabilité (exponentielle, gamma, lognormale), simulation de S
├── meteo_data.py          # Données météo Open-Meteo (pluie journalière, cache local)
├── devis.py               # Devis PDF
├── retrospective.ipynb    # Analyse rétrospective (notebook)
├── tests/                 # pytest (hors-ligne) + scripts de comparaison (réseau)
├── requirements.txt
└── cache/                 # Créé automatiquement – cache local des appels API
```

---

##  Répartition des rôles

| Module | Rôle | Mission |
|---|---|---|
| **A – Données météo** | `meteo_data.py` | Géocodage, API temps réel, historique ERA5, cache local |
| **B – Pricing** | `pricing.py`, `actuariat.py` | Seuil `s`, indemnité `I_t`, prime annuelle ; **ajustement de lois de probabilité** (exponentielle, gamma, lognormale) |
| **C – Rétrospective** | `retrospective.ipynb`, `actuariat.py` | Analyse R_nass / R_ass / P pour une année passée, graphiques |
| **D – Interface** | `app.py` | Application web Streamlit, assemblage des modules, devis |
| **E – Devis & qualité** | `devis.py`, `tests/` | Devis PDF, guide utilisateur, tests des cas limites |

---

##  Installation

### Prérequis

- Python 3.10+
- pip

### Installer les dépendances

```bash
pip install streamlit matplotlib numpy pandas requests scipy reportlab
```

Ou via le fichier requirements :

```bash
pip install -r requirements.txt
```

### Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`.  
Accessible sur mobile via l'IP locale : `http://<IP_machine>:8501`.

---

##  Utilisation

### Paramètres à saisir (barre latérale)

| Paramètre | Description | Exemple |
|---|---|---|
| Ville | Localisation du commerce | Nice |
| Code pays | Code ISO 2 lettres | FR |
| CA journalier max | Chiffre d'affaires max par jour (€) | 1 000 € |
| Coûts fixes journaliers | Charges fixes par jour (€) | 300 € |
| Pivot pluviométrique p̄l | Pluie (mm) au-delà de laquelle CA = 0 | 10 mm |
| Date de souscription | Début de la couverture | 01/01/2025 |
| Chargement de sécurité | Proportionnel à la prime pure (θ, en %) ou à l'écart-type des indemnités (α) | θ = 10 % |
| Frais de gestion g | Part de la prime commerciale couvrant les frais de l'assureur | 10 % |
| Modèle de prime pure | Empirique, ou loi de probabilité ajustée sur la pluie (exponentielle, gamma, lognormale) | Gamma |
| Fenêtre saisonnière | Demi-largeur (jours) des données utilisées autour de chaque jour | ± 15 j |

### De la prime pure à la prime commerciale

| Étape | Formule |
|---|---|
| Prime pure | PP = E[S], S = indemnités de la période |
| Chargement (principe de l'espérance) | C = θ · PP |
| Chargement (principe de l'écart-type) | C = α · σ(S), σ estimé sur les indemnités annuelles de l'historique |
| Prime chargée | PC = PP + C |
| Prime commerciale | P = PC / (1 − g) |

Avec θ = α = 0 et g = 0, on retrouve la prime pure. Code : `prime_commerciale()` dans `actuariat.py`.

### Onglets de l'application

####  Tarification & Devis
- Calcule la prime annuelle à partir de 30 ans d'historique ERA5
- Affiche prime, seuil de perte, prime/jour, nombre d'années d'historique
- Graphique de l'indemnité journalière attendue (saisonnalité)
- Génère un devis téléchargeable

####  Rétrospective
- Choisir une année passée (ex. 1998) ou une période de plusieurs jours (date de début + nombre de jours)
- Prime calculée **a priori** (données strictement antérieures à l'année)
- Résultat simulé **a posteriori** avec les vraies pluies
- Graphique cumulé + tableau des jours à perte

####  Rétrospective multi-années
- Backtest sur une plage d'années (ex. 1990–2024)
- Prime a priori vs pertes évitées a posteriori par année
- Statistiques : % années favorables, ratio indemnités/primes, réduction de variabilité

####  Lois de probabilité
- Prime pure selon les 4 modèles côte à côte
- Qualité d'ajustement (log-vraisemblance, AIC, BIC, Kolmogorov-Smirnov) et graphique densité / fonction de survie à un jour choisi, avec la zone [seuil ; pivot] qui détermine la prime
- Distribution simulée (Monte-Carlo) de la charge annuelle S : E[S], σ(S), VaR 99 %, TVaR 99 %, probabilité que les indemnités dépassent la prime ; jours indépendants ou chaîne de Markov
- Backtest comparatif des modèles hors échantillon (MAE, RMSE, biais, loss ratio, erreur journalière)

####  Météo en temps réel
- Pluie à l'instant via Open-Meteo
- Impact sur le résultat du jour selon les paramètres saisis
- Courbe des 30 derniers jours avec seuil et pivot visualisés

---

##  Modèle mathématique

### Résultat journalier sans assurance

$$R_t = f_t \times CA - Cf$$

avec :

$$f_t = \frac{\overline{pl} - pl_t}{\overline{pl}} \quad \text{si } 0 < pl_t < \overline{pl}, \quad f_t = 1 \text{ si } pl_t = 0, \quad f_t = 0 \text{ si } pl_t \geq \overline{pl}$$

### Seuil de perte

$$s = \overline{pl} \times \left(1 - \frac{Cf}{CA}\right)$$

Le client est à perte chaque jour où `pl_t > s`.

### Indemnité versée par l'assurance

$$I_t = \min\left(Cf,\ \frac{CA}{\overline{pl}}\,(pl_t - s)^+\right) = \max(0,\ -R_t)$$

Garantit `R_t + I_t ≥ 0` chaque jour.

### Prime annuelle

Somme sur 365 jours de l'espérance de l'indemnité, estimée sur l'historique avec une fenêtre saisonnière de ±15 jours :

$$P = \sum_{t=1}^{365} \mathbb{E}[I_t]$$

### Prime par loi de probabilité

Chaque jour est sec (probabilité 1 − p_t) ou pluvieux (probabilité p_t) ; la pluie d'un jour pluvieux suit une loi
exponentielle, gamma ou lognormale, dont les paramètres sont estimés par maximum de vraisemblance sur les jours de
l'historique à ± `fenetre` jours (fenêtre circulaire). Comme I(x) = min(Cf, (CA/pl̄)(x − s)⁺) est une « tranche » entre
s et pl̄ :

$$\mathbb{E}[I_t] = p_t \, \frac{CA}{\overline{pl}} \left( \mathbb{E}[X_t \wedge \overline{pl}] - \mathbb{E}[X_t \wedge s] \right)$$

avec une espérance limitée E[X ∧ d] en forme fermée pour chaque loi. **Seule la forme de la loi entre s et pl̄ compte** :
les pluies extrêmes n'influencent pas la prime pure. Le choix se fait par `params["modele"]`
(`"empirique"` par défaut, `"exponentielle"`, `"gamma"`, `"lognormale"`).

Points d'attention : l'exponentielle (1 paramètre) est la plus stable mais la moins flexible ; la gamma la contient
comme cas particulier ; la lognormale a une queue plus lourde. Un bon critère d'ajustement global (AIC) ne garantit pas
une bonne prime : seul le backtest hors échantillon (`comparer_modeles`) tranche. Les pluies étant corrélées d'un jour
à l'autre, la simulation de S propose une chaîne de Markov d'ordre 1 : elle ne change pas E[S] mais élargit σ(S) et les
quantiles. Avec le chargement « écart-type », σ(S) peut être calculé par simulation (`sigma_source="simulation"`).

---

##  Source des données météo

| Source | Usage |
|---|---|
| [Open-Meteo Archive API](https://open-meteo.com) | Historique ERA5 depuis 1940, sans clé API |
| Open-Meteo Forecast API | Données temps réel (derniers jours) |
| Open-Meteo Geocoding API | Coordonnées GPS d'une ville |

Les données sont mises en **cache local** dans `cache/` pour éviter de re-télécharger à chaque calcul.

---

##  Intégration entre modules

Les quatre fonctions contractuelles qui permettent à chaque module d'avancer indépendamment :

```python
# Module A
get_rainfall(ville, debut, fin) -> DataFrame  # [date, ville, precip_mm, source]

# Module B
price(params, historique) -> float  # prime commerciale annuelle en euros (modèle = params["modele"])

# Module C
backtest(params, annee) -> dict  # R_nass, R_ass, P, R_net, favorable, ...

# Module D
make_quote(params, prime) -> None  # génère et affiche le devis
```

Le module `actuariat.py` choisit la prime pure selon `params["modele"]` (`prime_pure()`), puis ajoute chargement et frais (`prime_commerciale()`).

---

##  Calendrier

| Période | Objectif |
|---|---|
| 6–9 nov | Réunion de lancement, signatures des fonctions, dépôt Git |
| 10–14 nov | Développement de chaque module en parallèle |
| 15–16 nov | Intégration et répétition |
| **16 nov** | **Draft** – démonstration (10 min) |
| 18–30 nov | Temps réel, loi ajustée, rétrospective multi-années |
| 1–8 déc | Devis PDF, tests, comparaison de villes |
| 9–12 déc | Gel des fonctionnalités, guide utilisateur, correction de bugs |
| **15 déc** | **Envoi de la version finale** (logiciel + user guide) |

---

##  Tests

```bash
pytest tests/ -v          # 133 tests hors-ligne, aucun accès réseau
python tests/comparaison_modeles.py Nice 1995 2024 15   # comparaison de modèles (réseau)
python tests/test_fenetre.py                            # meilleure fenêtre par ville (réseau)
```

---

##  requirements.txt

streamlit>=1.30.0
matplotlib>=3.7.0
numpy>=1.24.0
pandas>=2.0.0
requests>=2.28.0

---


## Auteur

Projet IMAFA 2026-2027 – Logiciel d'assurance de risque météorologique  
Encadrant : Marius AKRE
