"""Zugriff auf die vorgerechneten Messreihen (mvp_daten.json) und die gespeicherten Modellstände (mvp_modelle.npz)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import mvp_messung as M
import mvp_netz as N

ORDNER = Path(__file__).resolve().parent
ARTEN = ("planer", "sac", "ppo")
NAMEN = {"planer": "Planer mit gelerntem Modell", "sac": "SAC (ohne Modell)", "ppo": "PPO (ohne Modell)"}


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads((ORDNER / "mvp_daten.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def modelle() -> dict:
    with np.load(ORDNER / "mvp_modelle.npz") as z:
        return {k: z[k] for k in z.files}


def netz(seed: int, stand: int) -> N.Netz:
    vor = f"s{seed}_n{stand}_"
    gewichte = {k[len(vor):]: v for k, v in modelle().items() if k.startswith(vor)}
    return N.Netz.aus_gewichten(gewichte)


def verlauf(art: str, seed: int) -> list:
    return lade()[art]["seeds"][str(seed)]


def stand_eintrag(seed: int, stand: int) -> dict:
    """Eintrag des Planer-Lernlaufs zum gespeicherten Stand."""
    return next(e for e in verlauf("planer", seed) if e["schritte"] == stand)


def erreicht_alle(art: str) -> list:
    """Echte Schritte bis 80 % Erfolg je Zufalls-Seed (in Seed-Reihenfolge), None wenn nie erreicht."""
    d = lade()[art]["seeds"]
    return [M.erreicht_bei(d[s]) for s in sorted(d, key=int)]


def median_schritte(werte: list):
    """Median der Schritte; nicht erreicht zählt als unendlich. None, wenn der Median nicht erreicht ist."""
    v = sorted(float("inf") if w is None else float(w) for w in werte)
    n = len(v)
    m = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return None if m == float("inf") else m


def spanne(werte: list):
    """(kleinste, größte) erreichte Schrittzahl und die Zahl der Seeds ohne Erfolg."""
    ok = [w for w in werte if w is not None]
    return (min(ok) if ok else None), (max(ok) if ok else None), len(werte) - len(ok)


def median_kurve(art: str):
    """Gemeinsame Stützstellen (Schritte) und Median, Minimum, Maximum des Erfolgs über die Seeds (nur Punkte, die alle Seeds haben)."""
    d = lade()[art]["seeds"]
    stufen = None
    karten = []
    for s in sorted(d, key=int):
        karte = {e["schritte"]: e["erfolg"] for e in d[s]}
        karten.append(karte)
        stufen = set(karte) if stufen is None else stufen & set(karte)
    x = sorted(stufen)
    werte = np.array([[k[t] for t in x] for k in karten])
    return x, np.median(werte, axis=0), werte.min(axis=0), werte.max(axis=0)


def tiefe_werte(modell: str, bloecke: int):
    """Liste der (Erfolg, Belohnung) je Seed für das gewählte Modell und die Tiefe; beim wahren Modell genau ein Eintrag."""
    t = lade()["tiefe"]
    if modell == "wahr":
        return [tuple(t["wahr"][str(bloecke)])]
    stand = modell.replace("gelernt", "")
    return [tuple(t["gelernt"][stand][str(s)][str(bloecke)]) for s in sorted((int(k) for k in t["gelernt"][stand]))]


def horizont_median(stand: int, beginn: int = 0):
    """Median über die Seeds: Winkelfehler je Schritt (Median über die 100 Starts je Seed) und erster Schritt über der Schwelle.
    beginn: 0 = Vorhersage ab den Teststarts, sonst ab diesem Schritt derselben Bahnen."""
    h = lade()["horizont"]["staende"] if beginn == 0 else lade()["horizont"]["beginn"][str(beginn)]
    h = h[str(stand)]
    fehler = np.median(np.array([h[s]["median_fehler"] for s in sorted(h, key=int)]), axis=0)
    erster = float(np.median([h[s]["erster_ueber_schwelle"] for s in h]))
    return fehler, erster
