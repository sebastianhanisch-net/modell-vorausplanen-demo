"""Das Modell der Welt: ein kleines Netz, das lernt, wie sich die Beobachtung in einem Schritt ändert (numpy, mit Adam).

Eingang (cos, sin, omega/8, u/2), zwei Schichten mit je 32 tanh-Einheiten, Ausgang die normierte Änderung der drei Beobachtungswerte.
Nach dem Addieren wird (cos, sin) wieder auf Länge 1 gebracht und omega/8 auf [-1, 1] begrenzt. Belohnungen lernt das Netz nicht."""

from __future__ import annotations

import math

import numpy as np

import mvp_rng as R

H = 32                 # Neuronen je verdeckter Schicht
LERNRATE = 3e-3
STAPEL = 64
GROESSEN = (4, H, H, 3)
NAMEN = ("w1", "b1", "w2", "b2", "w3", "b3")


def startgewichte(seed: int, h: int = H) -> list:
    """Normalverteilt mit Streuung 1/sqrt(Eingänge), Verschiebungen 0, letzte Schicht auf ein Zehntel."""
    groessen = (4, h, h, 3)
    p, zaehler = [], 0
    for a, b in zip(groessen[:-1], groessen[1:]):
        n = a * b
        w = R.normal(seed, R.STROM_GEWICHTE, 0, np.arange(zaehler, zaehler + n)).reshape(a, b) / math.sqrt(a)
        zaehler += n
        p.append(w.astype(np.float32))
        p.append(np.zeros(b, np.float32))
    p[4] = (p[4] * 0.1).astype(np.float32)
    return p


class Netz:
    """Vorwärtsrechnung, Lernschritte (Adam, mittlerer quadrierter Fehler) und Vorhersage der nächsten Beobachtung."""

    def __init__(self, seed: int = 0, h: int = H, lernrate: float = LERNRATE):
        self.seed, self.h, self.lernrate = seed, h, lernrate
        self.p = startgewichte(seed, h)
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.t = 0
        self.ziehungen = 0                      # Zähler für die Stapelauswahl (läuft über alle Lernrunden weiter)
        self.skala = np.ones(3, np.float32)

    @staticmethod
    def eingang(obs, u):
        return np.concatenate([obs, (np.asarray(u, np.float32) / 2.0)[:, None]], axis=1).astype(np.float32)

    def schichten(self, x):
        """(Ausgabe Schicht 1, Ausgabe Schicht 2, Netzausgabe) zum Eingang x."""
        w1, b1, w2, b2, w3, b3 = self.p
        a1 = np.tanh(x @ w1 + b1)
        a2 = np.tanh(a1 @ w2 + b2)
        return a1, a2, a2 @ w3 + b3

    def gradient(self, x, z):
        """Gradient von mittlerem quadrierten Fehler (Mittel über Stapel und Ausgänge, Faktor 2/Stapelgröße) und der Fehler."""
        a1, a2, y = self.schichten(x)
        e = y - z
        gy = 2 * e / len(x)
        g3w, g3b = a2.T @ gy, gy.sum(0)
        g2 = (gy @ self.p[4].T) * (1 - a2 ** 2)
        g2w, g2b = a1.T @ g2, g2.sum(0)
        g1 = (g2 @ self.p[2].T) * (1 - a1 ** 2)
        g1w, g1b = x.T @ g1, g1.sum(0)
        return [g1w, g1b, g2w, g2b, g3w, g3b], float((e ** 2).mean())

    def adam(self, grad):
        self.t += 1
        for j, g in enumerate(grad):
            self.m[j] = 0.9 * self.m[j] + 0.1 * g
            self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
            mh = self.m[j] / (1 - 0.9 ** self.t)
            vh = self.v[j] / (1 - 0.999 ** self.t)
            self.p[j] -= (self.lernrate * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    def lerne(self, obs, u, nach, schritte: int, stapel: int = STAPEL) -> float:
        """`schritte` Lernschritte auf allen Daten; die Ausgabeskala wird aus den Daten neu bestimmt. Gibt den letzten Stapelfehler zurück."""
        x, d = self.eingang(obs, u), (nach - obs).astype(np.float32)
        self.skala = (d.std(axis=0) + 1e-6).astype(np.float32)
        z = d / self.skala
        fehler = 0.0
        for _ in range(schritte):
            i = R.ganzzahl(self.seed, R.STROM_STAPEL, 0, np.arange(self.ziehungen, self.ziehungen + stapel), len(x))
            self.ziehungen += stapel
            grad, fehler = self.gradient(x[i], z[i])
            self.adam(grad)
        return fehler

    def __call__(self, obs, u):
        """Nächste Beobachtung zu (N, 3) und Drehmoment (N,)."""
        y = self.schichten(self.eingang(obs, u))[2]
        n = obs + y * self.skala
        laenge = np.hypot(n[:, 0], n[:, 1]) + 1e-8
        n[:, 0] /= laenge
        n[:, 1] /= laenge
        n[:, 2] = np.clip(n[:, 2], -1.0, 1.0)
        return n

    def gewichte(self) -> dict:
        d = {name: q.copy() for name, q in zip(NAMEN, self.p)}
        d["skala"] = self.skala.copy()
        return d

    @classmethod
    def aus_gewichten(cls, d: dict) -> "Netz":
        netz = cls(0, int(d["w1"].shape[1]))
        netz.p = [np.array(d[n], np.float32) for n in NAMEN]
        netz.skala = np.array(d["skala"], np.float32)
        return netz


def wahres_modell(obs, u):
    """Dieselbe Rechnung wie die Welt, als Modell geschrieben: Beobachtung und Drehmoment -> nächste Beobachtung."""
    import mvp_welt as W

    theta = np.arctan2(obs[:, 1], obs[:, 0])
    omega = obs[:, 2] * 8.0
    theta2, omega2 = W.naechster(theta, omega, np.asarray(u, dtype=np.float64))
    return W.beobachtung(theta2, omega2)
