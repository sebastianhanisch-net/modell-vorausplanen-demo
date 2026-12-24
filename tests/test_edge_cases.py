"""Randfälle: ein Pendel, ein Block, Gleichstände, Grenzen (inklusive oder nicht), nie erreicht."""

import math

import numpy as np

import mvp_messung as M
import mvp_netz as N
import mvp_planer as P
import mvp_tabelle as T
import mvp_welt as W


def test_ein_einzelnes_pendel():
    lauf = W.fahre(W.Handregler(), np.array([math.pi]), np.array([0.0]))
    assert lauf["theta"].shape == (201, 1) and lauf["aktion"].shape == (200, 1)


def test_zwei_pendel():
    lauf = W.fahre(P.Planer(N.wahres_modell), np.array([math.pi, 0.0]), np.array([0.0, 0.0]))
    assert lauf["theta"].shape == (201, 2)
    assert W.erfolg_je_start(lauf["theta"]).tolist() == [True, True]


def test_schwelle_knapp_darueber_und_darunter():
    theta = np.zeros((201, 2))
    theta[151:, 0] = 0.3 + 1e-9    # knapp über der Grenze zählt nicht
    theta[151:, 1] = 0.3 - 1e-9
    assert W.erfolg_je_start(theta).tolist() == [False, True]


def test_nur_das_fenster_zaehlt():
    theta = np.full((201, 1), 2.0)
    theta[151:201] = 0.0
    assert W.erfolg_je_start(theta)[0]
    theta[151] = 0.31
    assert not W.erfolg_je_start(theta)[0]
    theta[151] = 0.0
    theta[150] = 3.0
    assert W.erfolg_je_start(theta)[0]


def test_gleichstand_nimmt_den_ersten_zug():
    class Gleich:
        def __call__(self, obs, u):
            return obs                      # Bewegung gleich Null: alle Folgen gleich bis auf die Momentkosten

    # mit Momentkosten ist der Zug 0 (Index 1) günstiger; ohne Unterschied zwischen -2 und +2 gewinnt der erste
    obs = W.beobachtung(np.array([1.0]), np.array([0.0]))
    assert P.Planer(Gleich(), 2, 2).akt(obs)[0] == 1
    kosten, _ = P.rolle_aus(Gleich(), obs, 1, 1)
    assert kosten[0, 0] == kosten[0, 2] > kosten[0, 1]


def test_ein_block():
    bahnen, kosten, beste = P.probierte_folgen(N.wahres_modell, W.beobachtung(np.array([1.0]), np.array([0.0]))[0], 1, 1)
    assert bahnen.shape == (3, 2) and kosten.shape == (3,) and 0 <= beste < 3


def test_median_mit_nicht_erreichten_laeufen():
    assert T.median_schritte([250, None, 750]) == 750
    assert T.median_schritte([None, None, 500]) is None
    assert T.median_schritte([250, 500]) == 375
    assert T.median_schritte([250, None]) is None
    assert T.spanne([250, None, 500]) == (250, 500, 1)
    assert T.spanne([None]) == (None, None, 1)


def test_erreicht_bei_exakt_80_prozent():
    assert M.erreicht_bei([{"schritte": 250, "erfolg": 0.8}]) == 250
    assert M.erreicht_bei([{"schritte": 250, "erfolg": 0.79}]) is None


def test_daten_mit_einem_uebergang():
    netz = N.Netz(1)
    obs = W.beobachtung(np.array([1.0]), np.array([0.0]))
    nach = W.beobachtung(np.array([1.1]), np.array([0.5]))
    netz.lerne(obs, np.array([2.0], np.float32), nach, 5)
    assert np.isfinite(netz(obs, np.array([2.0], np.float32))).all()
