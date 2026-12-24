"""Welt, Netz und Planer gegen Handrechnung."""

import math

import numpy as np
import pytest

import mvp_messung as M
import mvp_netz as N
import mvp_planer as P
import mvp_rng as R
import mvp_welt as W


def test_belohnung_haengend_und_oben():
    assert W.belohnung(np.array([math.pi]), np.array([0.0]), 0.0)[0] == pytest.approx(-math.pi ** 2)
    assert W.belohnung(np.array([0.0]), np.array([0.0]), 0.0)[0] == 0.0
    assert W.belohnung(np.array([0.5]), np.array([1.0]), 2.0)[0] == pytest.approx(-(0.25 + 0.1 + 0.004))


def test_ein_schritt_der_bewegung():
    theta, omega = W.naechster(np.array([0.5]), np.array([1.0]), 2.0)
    om = 1.0 + (15.0 * math.sin(0.5) + 3.0 * 2.0) * 0.05
    assert omega[0] == pytest.approx(om)
    assert theta[0] == pytest.approx(0.5 + om * 0.05)


def test_drehgeschwindigkeit_wird_begrenzt():
    _, omega = W.naechster(np.array([1.5]), np.array([7.9]), 2.0)
    assert omega[0] == 8.0


def test_winkel_liegt_in_minus_pi_bis_pi():
    w = W.winkel(np.array([0.0, math.pi, -math.pi, 3 * math.pi + 0.1, -7.0]))
    assert np.all(w >= -math.pi) and np.all(w < math.pi)
    assert w[0] == 0.0
    assert w[4] == pytest.approx(2 * math.pi - 7.0)


def test_beobachtung_und_zurueck():
    obs = W.beobachtung(np.array([1.0]), np.array([4.0]))
    assert obs.dtype == np.float32 and obs[0, 2] == pytest.approx(0.5)
    assert W.winkel_aus_beob(obs)[0] == pytest.approx(1.0, abs=1e-6)


def test_startzustaende_haengen_nur_von_seed_lauf_und_episode_ab():
    th, om = W.startzustaende(7, 5)
    th1, om1 = W.startzustaende(7, 1, 0, 3)
    assert th1[0] == th[3] and om1[0] == om[3]
    assert np.all(np.abs(th) <= math.pi) and np.all(np.abs(om) <= 1.0)
    assert not np.array_equal(W.startzustaende(7, 5, episode=1)[0], th)


def test_welt_startet_nach_200_schritten_neu():
    welt = W.Pendel(1, 3)
    enden = [bool(welt.schritt(np.array([1]))[2][0]) for _ in range(400)]
    assert enden.index(True) == 199 and sum(enden) == 2


def test_wahres_modell_stimmt_mit_der_welt():
    welt = W.Pendel(4, 11)
    for a in range(3):
        obs = welt.beob()
        erwartet = welt.schritt(np.full(4, a))[3]
        got = N.wahres_modell(obs, np.full(4, W.MOMENTE[a], np.float32))
        assert np.allclose(got, erwartet, atol=1e-5)


def test_netz_lernt_eine_einfache_aenderung():
    lauf = np.arange(200)
    th = (2 * R.uniform(5, R.STROM_START, lauf, 0) - 1) * math.pi
    om = (2 * R.uniform(5, R.STROM_START, lauf, 1) - 1) * 4
    a = R.ganzzahl(5, R.STROM_AKTION, lauf, 2, 3)
    obs = W.beobachtung(th, om)
    u = W.MOMENTE[a].astype(np.float32)
    nach = N.wahres_modell(obs, u)
    netz = N.Netz(1)
    vorher = M.modellfehler(netz)
    netz.lerne(obs, u, nach, 800)
    assert M.modellfehler(netz) < vorher / 2


def test_netzausgabe_bleibt_in_den_grenzen():
    netz = N.Netz(3)
    netz.p[5] = np.array([50.0, 50.0, 50.0], np.float32)        # große Verschiebung: omega wird begrenzt, (cos, sin) normiert
    netz.skala = np.ones(3, np.float32)
    out = netz(W.beobachtung(np.array([0.3, 2.0]), np.array([0.0, -8.0])), np.array([0.0, 2.0], np.float32))
    assert np.allclose(np.hypot(out[:, 0], out[:, 1]), 1.0, atol=1e-5)
    assert np.all(np.abs(out[:, 2]) <= 1.0)


def test_gewichte_speichern_und_laden():
    netz = N.Netz(4)
    netz.skala = np.array([0.1, 0.2, 0.3], np.float32)
    kopie = N.Netz.aus_gewichten(netz.gewichte())
    obs = W.beobachtung(np.array([0.4]), np.array([1.0]))
    u = np.array([2.0], np.float32)
    assert np.array_equal(netz(obs, u), kopie(obs, u))


def test_folgen_haben_die_richtige_form():
    f = P.alle_folgen(2, 3)
    assert f.shape == (9, 6)
    assert f[0].tolist() == [0] * 6 and f[-1].tolist() == [2] * 6
    assert f[1].tolist() == [0, 0, 0, 1, 1, 1]


def test_planer_nimmt_bei_einem_block_den_billigsten_zug():
    """Ein Block, ein Schritt: drei Folgen; die Kosten sind Zustand jetzt + 0,001 u^2 + Zustand danach."""
    obs = W.beobachtung(np.array([0.2]), np.array([0.5]))
    kosten = []
    for u in W.MOMENTE:
        nach = N.wahres_modell(obs, np.array([u], np.float32))
        kosten.append(float(P.kosten_zustand(obs)[0] + 0.001 * u ** 2 + P.kosten_zustand(nach)[0]))
    assert P.Planer(N.wahres_modell, 1, 1).akt(obs)[0] == int(np.argmin(kosten))


def test_planer_in_stapeln_gleich_wie_auf_einmal():
    th, om = W.startzustaende(9, 7)
    obs = W.beobachtung(th, om)
    a = P.Planer(N.wahres_modell, stapel=3).akt(obs)
    b = P.Planer(N.wahres_modell, stapel=100).akt(obs)
    assert np.array_equal(a, b)


def test_probierte_folgen_anfang_und_beste():
    obs = W.beobachtung(np.array([2.0]), np.array([0.0]))[0]
    bahnen, kosten, beste = P.probierte_folgen(N.wahres_modell, obs)
    assert bahnen.shape == (81, 21) and kosten.shape == (81,)
    assert np.allclose(bahnen[:, 0], 2.0, atol=1e-6)
    assert kosten[beste] == kosten.min()


def test_handregler_loest_alle_starts():
    assert W.auswerten(W.Handregler())[0] == 1.0


def test_zufall_loest_keinen_start():
    assert W.auswerten(W.Zufall())[0] == 0.0


def test_messung_und_abstimmung_haben_verschiedene_teststarts():
    assert W.TEST_SEED != W.ABSTIMM_TEST_SEED
    assert not np.allclose(W.startzustaende(W.TEST_SEED, 100)[0], W.startzustaende(W.ABSTIMM_TEST_SEED, 100)[0])


def test_erreicht_und_median():
    v = [{"schritte": 250, "erfolg": 0.1}, {"schritte": 500, "erfolg": 0.8}, {"schritte": 750, "erfolg": 0.2}]
    assert M.erreicht_bei(v) == 500
    assert M.erreicht_bei(v[:1]) is None


def test_sammle_zaehlt_echte_schritte():
    welt = W.Pendel(1, 2)
    daten = M.Daten()
    M.sammle(welt, daten, 30, None, 2)
    o, u, n = daten.felder()
    assert len(daten) == 30 and o.shape == (30, 3) and set(np.unique(u)) <= {-2.0, 0.0, 2.0}
    assert np.allclose(o[1:], n[:-1])                      # die nächste Beobachtung ist der Anfang des nächsten Übergangs
