"""Inläsning av SMHI-byvind (parameter 21) och hjälpfunktioner för stormsäsonger."""

from pathlib import Path
from urllib.request import urlopen

import pandas as pd

# Rådatan ligger i data/raw i repots rot och checkas inte in i git
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
BAS_URL = "https://opendata-download-metobs.smhi.se/api/version/1.0"

# De fyra stationerna som valdes i 01. Kust: Hanö och Harstena. Inland: Malexander och Kettstaka.
VALDA = {
    "Hanö A": 64020,
    "Harstena A": 87140,
    "Malexander A": 85050,
    "Kettstaka A": 85460,
}

OKT_MAR = [10, 11, 12, 1, 2, 3]     # stormsäsongen, vald i 02
SASONG_TIMMAR = 182.25 * 24         # timmar i en hel säsong oktober till mars


def fil_for(station):
    """Sökvägen till stationens CSV-fil i data/raw."""
    return RAW_DIR / f"smhi_p21_{station}_corrected-archive.csv"


def hamta_station(station):
    """Hämtar stationens korrigerade arkiv från SMHI, men bara om filen inte redan finns.

    Filen sparas i data/raw, så att notebooks kan köras om utan nya anrop mot SMHI.
    """
    fil = fil_for(station)
    fil.parent.mkdir(parents=True, exist_ok=True)
    if not fil.exists():
        url = f"{BAS_URL}/parameter/21/station/{station}/period/corrected-archive/data.csv"
        with urlopen(url) as svar:
            fil.write_bytes(svar.read())
    return fil


def las_in_station(station):
    """Läser en stations byvind och kvalitetsflagga, med tidpunkt i UTC som index."""
    fil = fil_for(station)
    # Antalet metadatarader skiljer sig mellan stationer, så rubrikraden letas upp
    with open(fil, encoding="utf-8-sig") as f:
        for nr, rad in enumerate(f):
            if rad.startswith("Datum;"):
                break
    d = pd.read_csv(fil, sep=";", skiprows=nr, usecols=[0, 1, 2, 3], encoding="utf-8-sig")
    d.columns = ["datum", "tid", "byvind", "kvalitet"]
    d["tidpunkt"] = pd.to_datetime(d["datum"] + " " + d["tid"], utc=True)
    return d.set_index("tidpunkt")[["byvind", "kvalitet"]]


def okt_mar(serie):
    """Behåller oktober till mars och tar bort saknade timmar."""
    return serie[serie.index.month.isin(OKT_MAR)].dropna()


def ladda_okt_mar(stationer=None):
    """Timvis byvind oktober till mars för alla valda stationer, som {stationsnamn: serie}."""
    stationer = VALDA if stationer is None else stationer
    return {namn: okt_mar(las_in_station(key)["byvind"]) for namn, key in stationer.items()}


def sasong(index):
    """Stormår: oktober till december räknas till nästa år, så vintern 2004/05 blir 2005."""
    return index.year + (index.month >= 10).astype(int)


def observerade_sasonger(x):
    """Antalet observerade säsonger: observerade timmar delat med timmarna i en hel säsong."""
    return len(x) / SASONG_TIMMAR
