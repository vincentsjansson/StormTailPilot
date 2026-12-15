"""Kontroller av GPD-likelihooden, ML-skattningen, returnivån och lagerregeln c^alfa."""

import numpy as np
from scipy.stats import genpareto

from stormtail.gpd import fit_gpd, gpd_nll, gpd_ppf, returniva
from stormtail.layers import lager_el


def test_likelihood_som_scipy():
    y = np.array([0.3, 1.2, 2.5, 4.0, 0.8])
    for sigma, xi in [(2.0, -0.1), (1.5, 0.2), (3.0, 0.0)]:
        egen = gpd_nll([np.log(sigma), xi], y)
        scipy_varde = -genpareto.logpdf(y, xi, scale=sigma).sum()
        assert np.isclose(egen, scipy_varde)


def test_omojlig_data_ger_oandligt():
    # Med xi = -0.5 och sigma = 1 ligger taket vid 2, så en storm på 3 är omöjlig
    assert gpd_nll([0.0, -0.5], np.array([0.5, 3.0])) == np.inf


def test_ml_hittar_parametrarna():
    rng = np.random.default_rng(1)
    y = genpareto.rvs(-0.1, scale=3.0, size=20_000, random_state=rng)
    sigma, xi, _ = fit_gpd(y)
    assert abs(sigma - 3.0) < 0.1
    assert abs(xi + 0.1) < 0.03


def test_kvantil_och_returniva_kontinuerliga_vid_xi_noll():
    assert np.isclose(gpd_ppf(0.9, 2.0, 1e-8), gpd_ppf(0.9, 2.0, 0.0))
    assert np.isclose(returniva(20, 3.0, 1e-10, 7.0, 100), returniva(20, 3.0, 0.0, 7.0, 100))


def test_pareto_ger_c_upphojt_till_alfa():
    alfa, c = 2.0, 1.2
    S = lambda x: np.where(x < 1.0, 1.0, x ** (-alfa))
    for A in (1.5, 4.0, 10.0):
        kvot = c * lager_el(S, A / c, A / c) / lager_el(S, A, A)
        assert np.isclose(kvot, c ** alfa)


def test_sasongsbootstrap_reproducerbar():
    import pandas as pd
    from stormtail.gpd import sasongsbootstrap

    # Tio påhittade säsonger med fem stormar var
    rng_data = np.random.default_rng(0)
    d = {"u": 20.0,
         "y": genpareto.rvs(-0.1, scale=3.0, size=50, random_state=rng_data),
         "sasong": np.repeat(np.arange(2001, 2011), 5),
         "S_k": pd.Series(1.0, index=np.arange(2001, 2011))}
    a = sasongsbootstrap(d, [10, 100], 20, np.random.default_rng(1))
    b = sasongsbootstrap(d, [10, 100], 20, np.random.default_rng(1))
    assert a[0].shape == (20, 2)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
