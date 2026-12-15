"""Lagerexemplet (08): stiliserad skadefunktion och förväntad skada i ett XoL-lager."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .declustering import runs_decluster
from .gpd import fit_gpd
from .data import observerade_sasonger

C_FAKTOR = 1.2     # system B har 20 % högre skada i varje storm


def lager_el(S, A, L):
    """Förväntad skada i lagret 'L xs A': integralen av överlevnadsfunktionen S från A till A + L."""
    return quad(S, A, A + L, limit=200)[0]


def lager_utbet(x, A, L):
    """Lagrets utbetalning för skadorna x."""
    return np.minimum(np.maximum(x - A, 0.0), L)


def gpd_S(v, u, sigma, xi):
    """P(toppbyn > v) för en storm: GPD-överlevnad ovanför tröskeln u."""
    z = np.maximum(1 + xi * (np.asarray(v, float) - u) / sigma, 0.0)
    s = np.exp(-(v - u) / sigma) if abs(xi) < 1e-9 else z ** (-1 / xi)
    return np.where(np.asarray(v) < u, 1.0, s)


def hazardmodell(x, q=0.99, r=24):
    """Hazardmodellen för en station: tröskel, stormfrekvens, v98 och GPD med fritt xi och xi = 0.

    Samma kedja som i 03 till 06: tröskel vid kvantilen q, deklustring med run-längd r,
    ML-skattning med fritt xi ("fri") och med xi = 0 ("xi0", där sigma är medelöverskottet).
    """
    u = x.quantile(q)
    y = runs_decluster(x, u, r)["topp"].to_numpy() - u
    s_hat, xi_hat, _ = fit_gpd(y)
    return {"u": u, "lam": len(y) / observerade_sasonger(x), "v98": x.quantile(0.98),
            "fri": (s_hat, xi_hat), "xi0": (y.mean(), 0.0)}


def S_skada(x, h, modell):
    """P(skada > x) per storm, med den stiliserade skadan (v / v98 - 1)^3."""
    sigma, xi = h[modell]
    v = h["v98"] * (1 + np.cbrt(np.asarray(x, float)))
    return gpd_S(v, h["u"], sigma, xi)


def skada_vid_T(T, h, modell):
    """Skadan per storm som i snitt överskrids en gång per T år: lam * S(x) = 1/T."""
    x_min = (h["u"] / h["v98"] - 1) ** 3          # skadan vid tröskeln u
    return brentq(lambda x: S_skada(x, h, modell) - 1 / (h["lam"] * T), x_min, 100)


def kvot_lager(T, h, modell, c=C_FAKTOR):
    """EL_B / EL_A för lagret 'A xs A', där A är skadan med returperiod T och B har c gånger högre skada."""
    A = skada_vid_T(T, h, modell)
    S = lambda x: S_skada(x, h, modell)
    return c * lager_el(S, A / c, A / c) / lager_el(S, A, A)


def alfa_lokal(x, h, modell, eps=1e-4):
    """Lokal Pareto-lutning -d log S / d log x vid skadan x."""
    lo, hi = S_skada(x * (1 - eps), h, modell), S_skada(x * (1 + eps), h, modell)
    return -(np.log(hi) - np.log(lo)) / (np.log(1 + eps) - np.log(1 - eps))
