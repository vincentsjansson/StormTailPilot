"""Kontroll av runs-deklustringen på en liten påhittad serie (samma test som i 03)."""

import pandas as pd
import pytest

from stormtail.declustering import runs_decluster

# Överskridanden av u = 20 vid timme 1, 2, 5 och 10. Glappen mellan dem är 1, 3 och 5 timmar.
TID = pd.date_range("2005-01-01", periods=11, freq="h")
SERIE = pd.Series([5, 21, 22, 5, 5, 23, 5, 5, 5, 5, 24], index=TID)


@pytest.mark.parametrize("r, vantat", [(2, 3), (3, 2), (4, 2), (5, 1)])
def test_antal_kluster(r, vantat):
    assert len(runs_decluster(SERIE, u=20, r=r)) == vantat


def test_topp_och_antal_timmar():
    kl = runs_decluster(SERIE, u=20, r=3)
    assert list(kl["topp"]) == [23, 24]
    assert list(kl["n_exc"]) == [3, 1]


def test_inga_overskridanden():
    assert runs_decluster(SERIE, u=100, r=24).empty
