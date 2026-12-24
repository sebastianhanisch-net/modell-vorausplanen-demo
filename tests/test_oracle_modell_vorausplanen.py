"""Orakel: jede Kerngröße auf einem anderen Rechenweg.

  Planer      vollständige Aufzählung aller Folgen mit itertools, jede einzeln ausgerollt (ohne gemeinsame Anfänge)
  Gradient    zentrale finite Differenzen in float64
  Bewegung    Schleife in reinem Python mit math.sin
  Erfolg      Schleife über die Schritte 151 bis 200
  Horizont    offene Vorhersage Schritt für Schritt nachgerechnet"""

import itertools
import math

import numpy as np
import pytest

import mvp_messung as M
import mvp_netz as N
import mvp_planer as P
import mvp_welt as W


def brute_force(modell, obs, bloecke, laenge):
    """Kosten jeder Folge einzeln; Aktion des ersten Schritts der billigsten (erste bei Gleichstand)."""
    beste, beste_kosten, alle = None, float("inf"), []
    for folge in itertools.product(range(3), repeat=bloecke):
        x = obs[None, :].copy()
        kosten = 0.0
        for a in folge:
            u = np.array([W.MOMENTE[a]], np.float32)
            for _ in range(laenge):
                theta, omega = math.atan2(float(x[0, 1]), float(x[0, 0])), float(x[0, 2]) * 8.0
                kosten += theta ** 2 + 0.1 * omega ** 2 + 0.001 * float(u[0]) ** 2
                x = modell(x, u)
        theta, omega = math.atan2(float(x[0, 1]), float(x[0, 0])), float(x[0, 2]) * 8.0
        kosten += theta ** 2 + 0.1 * omega ** 2
        alle.append(kosten)
        if kosten < beste_kosten:
            beste, beste_kosten = folge[0], kosten
    return beste, np.array(alle)


@pytest.mark.parametrize("modell_art", ["wahr", "netz"])
def test_planer_gegen_vollstaendige_aufzaehlung(modell_art):
    if modell_art == "wahr":
        modell = N.wahres_modell
    else:
        netz = N.Netz(2)
        netz.skala = np.array([0.1, 0.1, 0.05], np.float32)
        netz.p[4] = netz.p[4] * 10
        modell = netz
    th, om = W.startzustaende(17, 8)
    obs = W.beobachtung(th, om)
    kosten, _ = P.rolle_aus(modell, obs, 3, 2)
    a = P.Planer(modell, 3, 2).akt(obs)
    for i in range(len(obs)):
        aktion, alle = brute_force(modell, obs[i], 3, 2)
        assert kosten[i] == pytest.approx(alle, rel=1e-3, abs=1e-3), i
        assert alle[np.argsort(alle)[0]] == pytest.approx(kosten[i].min(), rel=1e-3, abs=1e-3)
        erlaubt = {j // 9 for j in np.flatnonzero(alle <= alle.min() + 1e-3)}       # Gleichstände: jeder billigste erste Zug ist richtig
        assert a[i] in erlaubt, (i, aktion)


def test_gradient_des_netzes_gegen_finite_differenzen():
    netz = N.Netz(5, h=6)
    netz.p = [q.astype(np.float64) for q in netz.p]
    rng = np.random.default_rng(0)
    x, z = rng.standard_normal((9, 4)), rng.standard_normal((9, 3))
    grad, _ = netz.gradient(x, z)

    def verlust():
        y = netz.schichten(x)[2]
        return float(((y - z) ** 2).sum() / len(x))        # gradient() rechnet mit 2 e / Stapelgröße, also Summe über Ausgänge durch Stapel

    eps = 1e-6
    for k, p in enumerate(netz.p):
        for index in list(np.ndindex(p.shape))[:: max(1, p.size // 12)]:
            alt = p[index]
            p[index] = alt + eps
            oben = verlust()
            p[index] = alt - eps
            unten = verlust()
            p[index] = alt
            assert grad[k][index] == pytest.approx((oben - unten) / (2 * eps), rel=1e-5, abs=1e-6), (k, index)


def test_bewegung_gegen_schleife_in_reinem_python():
    theta, omega = 2.5, -0.7
    th_np, om_np = np.array([theta]), np.array([omega])
    for k in range(100):
        u = [-2.0, 0.0, 2.0][(k * 7) % 3]
        omega = max(-8.0, min(8.0, omega + (15.0 * math.sin(theta) + 3.0 * u) * 0.05))
        theta = theta + omega * 0.05
        th_np, om_np = W.naechster(th_np, om_np, u)
        assert th_np[0] == pytest.approx(theta, abs=1e-9) and om_np[0] == pytest.approx(omega, abs=1e-9)


def test_erfolg_gegen_schleife():
    lauf = W.fahre(W.Handregler(), *W.startzustaende(3, 6), schritte=200)
    ok = W.erfolg_je_start(lauf["theta"])
    for i in range(6):
        erwartet = True
        for t in range(151, 201):
            w = math.atan2(math.sin(lauf["theta"][t, i]), math.cos(lauf["theta"][t, i]))
            erwartet = erwartet and abs(w) < 0.3
        assert bool(ok[i]) == erwartet


def test_offene_vorhersage_gegen_schritt_fuer_schritt():
    netz = N.Netz(8)
    netz.skala = np.array([0.05, 0.05, 0.05], np.float32)
    th, om = W.startzustaende(4, 3)
    akt = np.array([[0, 1, 2], [2, 2, 0], [1, 0, 1]])
    winkel = M.offene_vorhersage(netz, th, om, akt)
    obs = W.beobachtung(th, om)
    for t in range(3):
        obs = netz(obs, W.MOMENTE[akt[t]].astype(np.float32))
        assert np.allclose(winkel[t + 1], np.arctan2(obs[:, 1], obs[:, 0]), atol=1e-7)
    assert winkel.shape == (4, 3)


def test_wahres_modell_hat_keinen_horizontfehler():
    fehler, erster = M.horizontfehler(N.wahres_modell, schritte=10)
    assert fehler.max() < 1e-4 and erster == 11
