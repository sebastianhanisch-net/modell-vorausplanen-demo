"""Messungen mit dem Planer (nur numpy): Lernlauf mit Nachsammeln, Vorausschautiefe, Vorhersagefehler über den Horizont.

Lernlauf: 250 Schritte mit Zufallsaktionen, dann Modell lernen, auswerten, 250 Schritte mit dem Planer sammeln, wieder lernen ... Gezählt werden alle
echten Schritte, auch die zufälligen. „Erreicht“ ist die erste Auswertung mit mindestens 80 % Erfolg auf den 100 Teststarts."""

from __future__ import annotations

import numpy as np

import mvp_netz as N
import mvp_planer as P
import mvp_rng as R
import mvp_welt as W

RUNDE = 250                   # echte Schritte zwischen zwei Lernrunden und Auswertungen
LERNSCHRITTE = 1000           # Gradientenschritte je Runde
KURVE_BIS = 3000              # alle Lernläufe mindestens bis hier
MAX_SCHRITTE = 6000           # Obergrenze, falls 80 % noch nicht erreicht sind
SCHWELLE = 0.8
ZUSTAENDE_SEED = 555          # feste Zustände für den Modellfehler


def pruefzustaende(n: int = 2000, seed: int = ZUSTAENDE_SEED):
    """Gleichverteilte Zustände und Drehmomente für den Modellfehler (unabhängig von den Trainingsdaten)."""
    lauf = np.arange(n)
    th = (2 * R.uniform(seed, R.STROM_START, lauf, 0) - 1) * np.pi
    om = (2 * R.uniform(seed, R.STROM_START, lauf, 1) - 1) * W.WMAX
    a = R.ganzzahl(seed, R.STROM_AKTION, lauf, 2, W.N_AKT)
    return W.beobachtung(th, om), W.MOMENTE[a].astype(np.float32)


def modellfehler(netz) -> float:
    """Wurzel des mittleren quadrierten Fehlers einer Vorhersage (in Einheiten der Beobachtung) auf den Prüfzuständen."""
    obs, u = pruefzustaende()
    return float(np.sqrt(np.mean((netz(obs, u) - N.wahres_modell(obs, u)) ** 2)))


class Daten:
    """Gesammelte Übergänge (Beobachtung, Drehmoment, nächste Beobachtung)."""

    def __init__(self):
        self.o, self.u, self.n = [], [], []

    def __len__(self):
        return len(self.o)

    def dazu(self, obs, u, nach):
        self.o.append(np.array(obs, np.float32))
        self.u.append(float(u))
        self.n.append(np.array(nach, np.float32))

    def felder(self):
        return np.array(self.o, np.float32), np.array(self.u, np.float32), np.array(self.n, np.float32)


def sammle(welt, daten: Daten, schritte: int, politik, seed: int) -> None:
    """`schritte` echte Schritte in der Welt (eine Umgebung); politik=None heißt gleichverteilte Zufallsaktion."""
    obs = welt.beob()
    for _ in range(schritte):
        if politik is None:
            a = R.ganzzahl(seed, R.STROM_AKTION, 0, [len(daten)], W.N_AKT)
        else:
            a = politik.akt(obs)
        neu, _, _, letzte = welt.schritt(a)
        daten.dazu(obs[0], W.MOMENTE[a[0]], letzte[0])
        obs = neu


def lernlauf(seed: int, test_seed: int = W.TEST_SEED, bis: int = KURVE_BIS, maximum: int = MAX_SCHRITTE, h: int = N.H,
             lernschritte: int = LERNSCHRITTE, merke=None, melde=None) -> list:
    """Ein Lernlauf. Je Auswertung ein Eintrag (schritte, erfolg, belohnung, modellfehler). `merke(schritte, gewichte)` bekommt jeden Modellstand."""
    welt = W.Pendel(1, seed)
    netz = N.Netz(seed, h)
    planer = P.Planer(netz)
    daten = Daten()
    verlauf, erreicht = [], False
    sammle(welt, daten, RUNDE, None, seed)
    while True:
        netz.lerne(*daten.felder(), lernschritte)
        erfolg, r, _ = W.auswerten(planer, test_seed)
        eintrag = {"schritte": len(daten), "erfolg": erfolg, "belohnung": round(r, 2), "modellfehler": round(modellfehler(netz), 5)}
        verlauf.append(eintrag)
        erreicht = erreicht or erfolg >= SCHWELLE
        if merke is not None:
            merke(len(daten), netz.gewichte())
        if melde is not None:
            melde(eintrag)
        if (len(daten) >= bis and erreicht) or len(daten) >= maximum:
            return verlauf
        sammle(welt, daten, RUNDE, planer, seed)


def erreicht_bei(verlauf: list):
    """Echte Schritte bis zur ersten Auswertung mit mindestens 80 % Erfolg; None, wenn nie."""
    for e in verlauf:
        if e["erfolg"] >= SCHWELLE:
            return e["schritte"]
    return None


def tiefenpunkt(modell, bloecke: int, test_seed: int = W.TEST_SEED):
    """(Erfolg, mittlere Episodenbelohnung) des Planers mit gegebener Tiefe (bloecke * 5 Schritte)."""
    erfolg, r, _ = W.auswerten(P.Planer(modell, bloecke, P.LAENGE), test_seed)
    return erfolg, r


def offene_vorhersage(modell, theta0, omega0, aktionen):
    """Dieselben Züge nur im Modell: Startzustand (theta0, omega0) (Vektoren), aktionen (T, n). Gibt Winkelverlauf (T+1, n) zurück."""
    obs = W.beobachtung(theta0, omega0)
    winkel = np.empty((len(aktionen) + 1, len(theta0)))
    winkel[0] = W.winkel_aus_beob(obs)
    for t, a in enumerate(aktionen):
        obs = modell(obs, W.MOMENTE[a].astype(np.float32))
        winkel[t + 1] = W.winkel_aus_beob(obs)
    return winkel


def winkelabstand(a, b):
    """Betrag des kürzesten Winkelunterschieds."""
    return np.abs(W.winkel(a - b))


def horizontfehler_je_beginn(modell, beginne=(0,), test_seed: int = W.TEST_SEED, schritte: int = 60, schwelle: float = W.ERFOLG_WINKEL) -> dict:
    """Die 100 Teststarts werden in der wahren Welt vom Planer mit diesem Modell gesteuert. Ab jedem Schritt `beginn` dieser Bahn rechnet das Modell
    mit denselben Zügen allein `schritte` weit. Gibt {beginn: (Median des Winkelfehlers je Schritt, Median des ersten Schritts mit Fehler über der
    Schwelle)} zurück; wer die Schwelle bis zum Ende nicht überschreitet, zählt mit schritte+1."""
    theta, omega = W.startzustaende(test_seed, W.N_TEST)
    echt = W.fahre(P.Planer(modell), theta, omega, max(beginne) + schritte)
    ergebnis = {}
    for beginn in beginne:
        gedacht = offene_vorhersage(modell, echt["theta"][beginn], echt["omega"][beginn], echt["aktion"][beginn:beginn + schritte])
        fehler = winkelabstand(gedacht, echt["theta"][beginn:beginn + schritte + 1])
        ueber = fehler > schwelle
        erster = np.where(ueber.any(axis=0), ueber.argmax(axis=0), schritte + 1)
        ergebnis[beginn] = (np.median(fehler, axis=1), float(np.median(erster)))
    return ergebnis


def horizontfehler(modell, test_seed: int = W.TEST_SEED, schritte: int = 60, schwelle: float = W.ERFOLG_WINKEL):
    """Vorhersage ab den Teststarts (Beginn 0), siehe horizontfehler_je_beginn."""
    return horizontfehler_je_beginn(modell, (0,), test_seed, schritte, schwelle)[0]


def entscheidungszeit(modell, wiederholungen: int = 200, bloecke: int = P.BLOECKE) -> float:
    """Millisekunden je Entscheidung für einen einzelnen Zustand."""
    import time

    planer = P.Planer(modell, bloecke)
    obs = W.beobachtung(np.array([2.5]), np.array([0.3]))
    planer.akt(obs)
    t = time.perf_counter()
    for _ in range(wiederholungen):
        planer.akt(obs)
    return (time.perf_counter() - t) / wiederholungen * 1000.0
