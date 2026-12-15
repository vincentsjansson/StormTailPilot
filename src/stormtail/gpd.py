"""GPD-likelihood, egen ML-skattning, returnivåer och säsongsbootstrap (05 och 06)."""

import numpy as np
from scipy.optimize import minimize


def gpd_nll(params, y):
    """Negativ log-likelihood för GPD med params = (log sigma, xi).

    Om någon storm ligger ovanför modellens tak (1 + xi*y/sigma <= 0) är datan
    omöjlig under de parametrarna, och då returneras oändligheten.
    """
    log_sigma, xi = params
    sigma = np.exp(log_sigma)
    z = 1 + xi * y / sigma
    if np.any(z <= 0):
        return np.inf
    n = len(y)
    if abs(xi) < 1e-6:                    # exponentialfallet, xi nära 0
        return n * log_sigma + y.sum() / sigma
    return n * log_sigma + (1 + 1 / xi) * np.log(z).sum()


def fit_gpd(y):
    """ML-skattning av GPD för överskotten y. Returnerar (sigma, xi, log-likelihood).

    Startar i exponentialfallet (sigma = medelöverskottet, xi = 0) och minimerar
    gpd_nll med Nelder-Mead på (log sigma, xi), så att sigma alltid blir positiv.
    """
    res = minimize(gpd_nll, x0=[np.log(y.mean()), 0.0], args=(y,), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    return np.exp(res.x[0]), res.x[1], -res.fun


def gpd_ppf(p, sigma, xi):
    """GPD-kvantilen y_p = sigma/xi * ((1 - p)^(-xi) - 1), exponentialfallet när xi är nära 0."""
    if abs(xi) < 1e-6:
        return -sigma * np.log(1 - p)
    return sigma / xi * ((1 - p) ** (-xi) - 1)


def returniva(u, sigma, xi, lam, N):
    """Returnivån z_N: nivån som i snitt överskrids en gång per N år.

    z_N = u + sigma/xi * ((lam*N)^xi - 1), och u + sigma*log(lam*N) när xi = 0,
    där lam är antalet stormar (kluster) per säsong.
    """
    N = np.asarray(N, dtype=float)
    if abs(xi) < 1e-9:
        return u + sigma * np.log(lam * N)
    return u + sigma / xi * ((lam * N) ** xi - 1)


def sasongsbootstrap(d, N, B, rng):
    """Säsongsbootstrap av returnivåer (06).

    Drar hela säsonger med återläggning för att bygga B påhittade historier lika långa
    som den verkliga. För varje historia skattas stormfrekvensen och GPD:n om, och
    returnivån räknas för returperioderna N, både med fritt xi och med xi = 0.

    d    dict från stormtail.declustering.stormar
    N    returperiod eller rutnät av returperioder (år)
    B    antal bootstrap-omgångar
    rng  numpy-slumpgenerator (samma generator ger samma dragningar)

    Returnerar två arrayer med en rad per omgång: (fritt xi, xi = 0).
    """
    sasonger = d["S_k"].index.to_numpy()
    y_per_sasong = {k: d["y"][d["sasong"] == k] for k in sasonger}
    z_fri, z_xi0 = [], []
    for _ in range(B):
        drag = rng.choice(sasonger, size=len(sasonger), replace=True)
        yb = np.concatenate([y_per_sasong[k] for k in drag])
        lam_b = len(yb) / d["S_k"].loc[drag].sum()
        s_b, xi_b, _ = fit_gpd(yb)
        z_fri.append(returniva(d["u"], s_b, xi_b, lam_b, N))
        z_xi0.append(returniva(d["u"], yb.mean(), 0.0, lam_b, N))
    return np.array(z_fri), np.array(z_xi0)
