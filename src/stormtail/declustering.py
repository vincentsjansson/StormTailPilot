"""Deklustring med runs-metoden (03)."""

import pandas as pd

from .data import SASONG_TIMMAR, sasong


def runs_decluster(x, u, r):
    """Delar in timmar över tröskeln i kluster (stormar) med runs-metoden.

    x  timvis byvind (m/s) med tidsindex, redan filtrerad till oktober till mars
    u  tröskel (m/s)
    r  run-längd i timmar: ett kluster slutar när det gått mer än r timmar
       till nästa timme över tröskeln

    Returnerar en rad per kluster med start, slut, topptid, topp och
    antal timmar över tröskeln (n_exc).
    """
    exc = x[x > u].dropna()                      # bara timmar över tröskeln
    if exc.empty:
        return pd.DataFrame(columns=["start", "slut", "topptid", "topp", "n_exc"])

    # Timmar sedan föregående överskridande. Ett glapp större än r startar ett nytt kluster.
    gap_h = exc.index.to_series().diff().dt.total_seconds() / 3600
    ny = gap_h.isna() | (gap_h > r)
    kluster_id = ny.cumsum().values

    g = exc.groupby(kluster_id)
    return pd.DataFrame({
        "start":   g.apply(lambda s: s.index.min()),
        "slut":    g.apply(lambda s: s.index.max()),
        "topptid": g.idxmax(),
        "topp":    g.max(),
        "n_exc":   g.size(),
    }).reset_index(drop=True)


def stormar(x, u, r):
    """Stormarna vid tröskeln u och run-längden r, med det som returnivåerna behöver.

    Returnerar en dict med tröskeln u, överskotten y (en topp per storm minus u),
    säsongen för varje storm, andelen observerad tid per säsong S_k, antalet
    observerade säsonger S och stormfrekvensen lam = antal stormar / S.
    """
    kl = runs_decluster(x, u, r)
    y = kl["topp"].to_numpy() - u
    storm_sasong = sasong(pd.DatetimeIndex(kl["topptid"])).to_numpy()
    S_k = x.groupby(sasong(x.index)).size() / SASONG_TIMMAR
    return {"u": u, "r": r, "y": y, "sasong": storm_sasong, "S_k": S_k,
            "S": S_k.sum(), "lam": len(y) / S_k.sum()}
