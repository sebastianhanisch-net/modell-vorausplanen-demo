"""Der Planer: im Modell alle Zugfolgen ausprobieren, den ersten Zug der besten nehmen, beim nächsten Schritt neu planen.

Eine Zugfolge besteht aus `bloecke` Blöcken zu je `laenge` Schritten; in einem Block bleibt das Drehmoment gleich. Das ergibt 3^bloecke Folgen.
Die Folgen teilen sich die Anfänge: Ein Block wird für alle Vorgänger gemeinsam gerechnet, gerechnet wird also nur, was neu ist.
Bewertet wird mit derselben Formel wie die Belohnung der Welt (die Formel ist vorgegeben, das Modell lernt sie nicht): die Summe der Kosten
über alle Schritte plus Kosten des Endzustands (ohne Drehmomentanteil)."""

from __future__ import annotations

import itertools

import numpy as np

import mvp_welt as W

BLOECKE, LAENGE = 4, 5   # 81 Folgen, 20 Schritte = 1 s


def kosten_zustand(obs):
    """theta^2 + 0,1 omega^2 einer Beobachtung (ohne Drehmoment)."""
    theta = np.arctan2(obs[:, 1], obs[:, 0])
    return theta ** 2 + 0.1 * (obs[:, 2] * 8.0) ** 2


def rolle_aus(modell, obs, bloecke: int = BLOECKE, laenge: int = LAENGE, merken: bool = False):
    """Alle Folgen ab den Zuständen obs (N, 3) im Modell ausrollen.

    Gibt (Kosten (N, 3^bloecke), Verlauf) zurück; die Folge Nummer i hat als Block-Aktionen die Ziffern von i zur Basis 3 (erster Block höchste
    Stelle). Mit merken=True ist Verlauf eine Liste der Beobachtungen nach jedem Schritt, je Eintrag (N, 3^k, 3) mit dem Blockstand k."""
    n = len(obs)
    x = np.asarray(obs, np.float32)
    kosten = np.zeros(n)
    verlauf = []
    breite = 1
    for _ in range(bloecke):
        x = np.repeat(x, W.N_AKT, axis=0)
        kosten = np.repeat(kosten, W.N_AKT)
        breite *= W.N_AKT
        u = np.tile(W.MOMENTE.astype(np.float32), n * breite // W.N_AKT)
        for _ in range(laenge):
            kosten += kosten_zustand(x) + 0.001 * u ** 2
            x = modell(x, u)
            if merken:
                verlauf.append(x.reshape(n, breite, 3))
    kosten += kosten_zustand(x)
    return kosten.reshape(n, breite), verlauf


def alle_folgen(bloecke: int = BLOECKE, laenge: int = LAENGE) -> np.ndarray:
    """Alle Folgen als Aktionsindizes, Form (3^bloecke, bloecke*laenge), in der Reihenfolge von rolle_aus."""
    b = np.array(list(itertools.product(range(W.N_AKT), repeat=bloecke)), dtype=np.int64)
    return np.repeat(b, laenge, axis=1)


class Planer:
    """Politik: je Zustand alle Folgen im Modell ausrollen und die erste Aktion der billigsten Folge nehmen (bei Gleichstand die erste)."""

    def __init__(self, modell, bloecke: int = BLOECKE, laenge: int = LAENGE, stapel: int = 100):
        self.modell, self.bloecke, self.laenge, self.stapel = modell, bloecke, laenge, stapel

    def start(self, n):
        pass

    def akt(self, obs):
        schritt = max(1, min(self.stapel, len(obs)))
        ergebnis = np.empty(len(obs), np.int64)
        breite = W.N_AKT ** self.bloecke
        for i in range(0, len(obs), schritt):
            kosten, _ = rolle_aus(self.modell, obs[i : i + schritt], self.bloecke, self.laenge)
            ergebnis[i : i + schritt] = np.argmin(kosten, axis=1) // (breite // W.N_AKT)
        return ergebnis


def probierte_folgen(modell, obs, bloecke: int = BLOECKE, laenge: int = LAENGE):
    """Für EINEN Zustand (3,): Winkelverläufe aller Folgen (3^bloecke, bloecke*laenge+1), Kosten je Folge und Nummer der besten."""
    obs = np.asarray(obs, np.float32)[None, :]
    kosten, verlauf = rolle_aus(modell, obs, bloecke, laenge, merken=True)
    anzahl = kosten.shape[1]
    bahnen = np.empty((anzahl, len(verlauf) + 1))
    bahnen[:, 0] = W.winkel_aus_beob(obs)[0]
    for t, x in enumerate(verlauf):
        breite = x.shape[1]
        bahnen[:, t + 1] = np.repeat(W.winkel_aus_beob(x[0]), anzahl // breite)
    return bahnen, kosten[0], int(np.argmin(kosten[0]))
