"""Die Welt: ein Pendel, das aufgeschwungen und oben gehalten werden soll (nur numpy).

Winkel theta = 0 ist oben. Je Schritt von 0,05 s wirkt das Drehmoment u aus drei Werten (-2, 0, +2); die Drehgeschwindigkeit ist auf 8 begrenzt.
Gravitation 10, Masse und Länge 1. Belohnung je Schritt: -(theta^2 + 0,1·omega^2 + 0,001·u^2), mit dem Zustand vor dem Schritt und theta in [-pi, pi).
Beobachtet werden (cos theta, sin theta, omega/8). Eine Episode hat 200 Schritte, einen Endzustand gibt es nicht.

Erfolg eines Starts: In jedem der Schritte 151 bis 200 liegt der Winkel unter 0,3 rad. Erfolgsquote = Anteil der Teststarts mit Erfolg.

Startzustände kommen aus SplitMix64 (mvp_rng): theta gleichverteilt in [-pi, pi], omega in [-1, 1]."""

from __future__ import annotations

import math

import numpy as np

import mvp_rng as R

DT, GRAVITATION, WMAX, T_EP = 0.05, 10.0, 8.0, 200
MOMENTE = np.array([-2.0, 0.0, 2.0])
N_AKT, D_OBS = 3, 3
ERFOLG_AB, ERFOLG_WINKEL = 151, 0.3
TEST_SEED = 1000          # Teststarts der Messung
ABSTIMM_TEST_SEED = 500   # Teststarts, auf denen Einstellungen gewählt werden
N_TEST = 100


def winkel(theta):
    """Winkel auf [-pi, pi) bringen."""
    return (theta + math.pi) % (2 * math.pi) - math.pi


def naechster(theta, omega, u):
    """Ein Zeitschritt der Bewegung: (theta, omega) -> (theta', omega')."""
    omega2 = omega + (3 * GRAVITATION / 2.0 * np.sin(theta) + 3.0 * u) * DT
    omega2 = np.clip(omega2, -WMAX, WMAX)
    return theta + omega2 * DT, omega2


def belohnung(theta, omega, u):
    """Belohnung eines Schritts aus dem Zustand vor dem Schritt."""
    return -(winkel(theta) ** 2 + 0.1 * omega ** 2 + 0.001 * u ** 2)


def beobachtung(theta, omega):
    """(cos theta, sin theta, omega/8) als float32, Form (n, 3)."""
    return np.stack([np.cos(theta), np.sin(theta), omega / 8.0], 1).astype(np.float32)


def winkel_aus_beob(obs):
    return np.arctan2(obs[..., 1], obs[..., 0])


def startzustaende(seed: int, n: int, episode: int = 0, erster: int = 0):
    """Startzustände der Umgebungen erster..erster+n-1 in der gegebenen Episode: (theta, omega)."""
    lauf = np.arange(erster, erster + n)
    u1 = R.uniform(seed, R.STROM_START, lauf, 2 * episode)
    u2 = R.uniform(seed, R.STROM_START, lauf, 2 * episode + 1)
    return (2.0 * u1 - 1.0) * math.pi, 2.0 * u2 - 1.0


class Pendel:
    """n Pendel nebeneinander; nach 200 Schritten startet jedes von selbst neu."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed
        self.episode = np.zeros(n, np.int64)
        self.t = np.zeros(n, np.int64)
        self.th, self.om = startzustaende(seed, n, 0)

    def _neu(self, idx):
        for i in idx:
            self.episode[i] += 1
            th, om = startzustaende(self.seed, 1, int(self.episode[i]), int(i))
            self.th[i], self.om[i], self.t[i] = th[0], om[0], 0

    def beob(self):
        return beobachtung(self.th, self.om)

    def schritt(self, a):
        """a: Aktionsindizes (n,). Gibt (Beobachtung, Belohnung, Zeitende, Beobachtung vor dem Neustart) zurück."""
        u = MOMENTE[a]
        r = belohnung(self.th, self.om, u)
        self.th, self.om = naechster(self.th, self.om, u)
        self.t += 1
        letzte = self.beob()
        ende = self.t >= T_EP
        if ende.any():
            self._neu(np.flatnonzero(ende))
        return self.beob(), r.astype(np.float32), ende, letzte


def fahre(politik, theta, omega, schritte: int = T_EP):
    """Eine Politik ab gegebenen Startzuständen laufen lassen (Vektor), ohne Neustart.

    politik: start(n) und akt(obs) -> Aktionsindizes. Gibt dict mit theta/omega (schritte+1, n), aktionen und belohnung (schritte, n)."""
    n = len(theta)
    th, om = np.array(theta, float), np.array(omega, float)
    ths, oms = np.empty((schritte + 1, n)), np.empty((schritte + 1, n))
    akt = np.empty((schritte, n), np.int64)
    rew = np.empty((schritte, n))
    ths[0], oms[0] = th, om
    politik.start(n)
    for t in range(schritte):
        a = np.asarray(politik.akt(beobachtung(th, om)))
        u = MOMENTE[a]
        akt[t], rew[t] = a, belohnung(th, om, u)
        th, om = naechster(th, om, u)
        ths[t + 1], oms[t + 1] = th, om
    return {"theta": ths, "omega": oms, "aktion": akt, "belohnung": rew}


def erfolg_je_start(theta_verlauf):
    """theta_verlauf (schritte+1, n): True je Start, wenn jeder Winkel der Schritte 151..200 unter 0,3 liegt."""
    fenster = theta_verlauf[ERFOLG_AB : T_EP + 1]
    return np.all(np.abs(winkel(fenster)) < ERFOLG_WINKEL, axis=0)


def auswerten(politik, test_seed: int = TEST_SEED, n: int = N_TEST):
    """(Erfolgsquote, mittlere Episodenbelohnung, Erfolg je Start) auf n festen Teststarts."""
    th, om = startzustaende(test_seed, n)
    lauf = fahre(politik, th, om, T_EP)
    ok = erfolg_je_start(lauf["theta"])
    return float(ok.mean()), float(lauf["belohnung"].sum(axis=0).mean()), ok


class Handregler:
    """Regler von Hand mit denselben drei Aktionen: weit weg von oben Energie zuführen, nahe oben halten."""

    def start(self, n):
        pass

    def akt(self, obs):
        th = winkel_aus_beob(obs)
        om = obs[:, 2] * 8.0
        energie = om ** 2 / 6.0 + 5.0 * np.cos(th)
        schwung = np.where(om * (5.0 - energie) >= 0, 2, 0)
        soll = -(12.0 * th + 3.0 * om)
        halten = np.where(soll > 0.7, 2, np.where(soll < -0.7, 0, 1))
        return np.where((np.abs(th) < 0.5) & (np.abs(om) < 3.0), halten, schwung)


class Zufall:
    """Gleichverteilte Zufallsaktion (SplitMix64)."""

    def __init__(self, seed: int = 0):
        self.seed, self.k = seed, 0

    def start(self, n):
        self.k = 0

    def akt(self, obs):
        n = len(obs)
        a = R.ganzzahl(self.seed, R.STROM_AKTION, np.arange(n), self.k, N_AKT)
        self.k += 1
        return a
