"""Jede Zahl aus README und festem App-Text, aus den gespeicherten Messreihen (mvp_daten.json) nachgerechnet.

Die Messreihen selbst prüft `python tools/mvp_erzeugen.py --check`; hier laufen dazu nur kleine Stichproben neu."""

import re
from pathlib import Path

import numpy as np
import pytest

import mvp_constants as C
import mvp_evaluation as ev
import mvp_messung as M
import mvp_netz as N
import mvp_planer as P
import mvp_tabelle as T
import mvp_welt as W

WURZEL = Path(__file__).resolve().parent.parent
README = (WURZEL / "README.md").read_text(encoding="utf-8")
APP = (WURZEL / "app.py").read_text(encoding="utf-8")
DATEN = T.lade()


def _erreicht(art):
    return T.erreicht_alle(art)


def test_zehn_laeufe_je_verfahren():
    for art in T.ARTEN:
        assert len(_erreicht(art)) == 10, art


def test_planer_echte_schritte():
    w = _erreicht("planer")
    assert w == [750, 500, 250, 500, 1000, 250, 250, 750, 500, 250]
    assert T.median_schritte(w) == 500 and T.spanne(w) == (250, 1000, 0)
    assert "Median 500 echte Schritte" in README and "zwischen 250 und 1.000" in README


def test_ohne_modell_echte_schritte():
    sac, ppo = _erreicht("sac"), _erreicht("ppo")
    assert sac == [3000, 1250, 750, 1000, 1000, 1500, 1250, 1250, 1000, 2500]
    assert ppo == [4608, 3072, 4608, 3584, 4608, 4608, 6144, 5120, 5120, 4608]
    assert T.median_schritte(sac) == 1250 and T.spanne(sac) == (750, 3000, 0)
    assert T.median_schritte(ppo) == 4608 and T.spanne(ppo) == (3072, 6144, 0)
    assert "SAC im Median 1.250 (zwischen 750 und 3.000), PPO im Median 4.608 (zwischen 3.072 und 6.144)" in README


def test_auswertungsabstand():
    for art, abstand in (("planer", 250), ("sac", 250), ("ppo", 512)):
        for seed, eintraege in DATEN[art]["seeds"].items():
            schritte = [e["schritte"] for e in eintraege]
            assert schritte == [abstand * (i + 1) for i in range(len(schritte))], (art, seed)
    assert "Auswertung alle 250 Schritte (PPO: nach jedem Stapel von 512 Schritten)" in README


def test_kernaussage_des_planes():
    """„Mit gelerntem Modell reichen wenige hundert echte Schritte“: Median unter 1.000 und unter beiden Verfahren ohne Modell."""
    med = {art: T.median_schritte(_erreicht(art)) for art in T.ARTEN}
    assert med["planer"] < 1000 and med["planer"] < med["sac"] < med["ppo"]
    assert ev.verdict_kern(med["planer"], med["sac"], med["ppo"], 10, 10, 1.0, 0.1)[0] == "success"


def test_ein_lauf_bleibt_nicht_gut():
    v = {e["schritte"]: e["erfolg"] for e in DATEN["planer"]["seeds"]["10"]}
    assert v[250] >= 0.8 and min(v.values()) < 0.5 and v[2750] < 0.5 and v[3000] == pytest.approx(0.91)
    assert "Zufalls-Seed 10" in README and "91 %" in README


def test_horizont_ab_den_teststarts_reicht_ueber_die_planung():
    for stand in C.STAENDE:
        _, erster = T.horizont_median(stand)
        assert erster > P.BLOECKE * P.LAENGE, stand


def test_horizont_bei_spaeterem_beginn():
    assert C.BEGINNE == (50, 100) and set(DATEN["horizont"]["beginn"]) == {"50", "100"}
    f500, e500 = T.horizont_median(500)
    assert e500 == 35.5 and f500[20] == pytest.approx(0.06, abs=0.005)
    assert [T.horizont_median(500, b)[1] for b in C.BEGINNE] == [21.0, 18.0]
    assert [round(float(T.horizont_median(500, b)[0][20]), 2) for b in C.BEGINNE] == [0.31, 0.44]
    assert T.horizont_median(3000)[1] == 37.5 and [T.horizont_median(3000, b)[1] for b in C.BEGINNE] == [29.5, 31.25]
    assert "ab Schritt 35,5" in README and "nach 3.000 ab 37,5" in README and "bei 500 ab 21 bzw. 18" in README
    assert "0,31 bzw. 0,44 rad" in README and "bei 3.000 ab 29,5 bzw. 31" in README


def test_keine_erfolgsaussage_ohne_geloeste_aufgabe():
    """„Für die Planung reicht das“ nur, wenn alle Läufe des Standes die Aufgabe lösen."""
    for stand in C.STAENDE:
        n_gut = sum(T.stand_eintrag(s, stand)["erfolg"] >= M.SCHWELLE for s in C.SEEDS)
        fehler, erster = T.horizont_median(stand)
        spaeter = min(T.horizont_median(stand, b)[1] for b in C.BEGINNE)
        art, text = ev.verdict_vorhersage(float(fehler[20]), erster, 20, stand, n_gut, len(C.SEEDS), spaeter)
        assert ("reicht das" in text) == (art == "success")
        assert art != "success" or n_gut == len(C.SEEDS), stand
    assert [sum(T.stand_eintrag(s, st)["erfolg"] >= M.SCHWELLE for s in C.SEEDS) for st in (250, 500, 3000)] == [4, 7, 10]


def test_planer_nach_250_500_und_3000_schritten():
    for stand, mittel, gut in ((250, 0.52, 4), (500, 0.789, 7), (3000, 0.991, 10)):
        erfolge = [T.stand_eintrag(s, stand)["erfolg"] for s in C.SEEDS]
        assert np.mean(erfolge) == pytest.approx(mittel, abs=0.005)
        assert sum(e >= 0.8 for e in erfolge) == gut
    assert "52 %" in README and "79 %" in README and "99 %" in README


def test_tiefe_wahres_modell():
    t = DATEN["tiefe"]["wahr"]
    assert t["1"][0] == pytest.approx(0.13) and t["2"][0] == pytest.approx(0.96)
    assert t["3"][0] == t["4"][0] == t["5"][0] == 1.0
    assert max(t, key=lambda b: t[b][1]) == "4"


def test_tiefe_gelernt_nach_500_und_3000():
    def mittel(modell, b):
        return ev.mittelwerte(T.tiefe_werte(modell, b))

    assert mittel("gelernt500", 2)[0] == pytest.approx(0.886, abs=0.001)
    assert mittel("gelernt500", 4)[0] == pytest.approx(0.789, abs=0.001)
    assert mittel("gelernt500", 6)[0] == pytest.approx(0.763, abs=0.001)
    assert mittel("gelernt500", 4)[2] == 0.0                          # ein Lauf schafft mit 500 Schritten nichts
    assert mittel("gelernt3000", 4)[0] == pytest.approx(0.991, abs=0.001)


def test_laenger_schauen_getrennt_nach_mittel_und_laeufen():
    """Im Mittel schlechter, in acht von zehn Läufen besser: zwei Läufe brechen ein (nach 500 Schritten)."""
    e = {b: [p[0] for p in T.tiefe_werte("gelernt500", b)] for b in (2, 4, 6)}
    for b in (4, 6):
        assert sum(x > y for x, y in zip(e[b], e[2])) == 8 and sum(x < y for x, y in zip(e[b], e[2])) == 2
    assert sorted(x for x, y in zip(e[4], e[2]) if x < y) == [pytest.approx(0.0), pytest.approx(0.43)]
    assert "im Mittel 89 % bei 10, 79 % bei 20 und 76 % bei 30 Schritten" in README
    assert "bei 20 Schritten auf 0 % und 43 %" in README and "die anderen acht werden mit 20 und mit 30 Schritten besser" in README


def test_wahres_modell_bei_30_schritten():
    assert DATEN["tiefe"]["wahr"]["6"][0] == pytest.approx(0.99)
    assert "bei 30 Schritten 99 % und schlechtere Belohnung" in README


def test_handregler_und_zufall():
    assert DATEN["tiefe"]["handregler"][0] == 1.0
    assert DATEN["tiefe"]["zufall"][0] == 0.0
    assert W.auswerten(W.Handregler())[1] == pytest.approx(DATEN["tiefe"]["handregler"][1], abs=0.5)


def test_app_nennt_die_abstimmung_richtig():
    zeilen = [z.split() for z in (WURZEL / "tools" / "abstimmung_vorarbeit.txt").read_text(encoding="utf-8").splitlines() if not z.startswith("#")]
    namen = {art: {z[2] for z in zeilen if z[0] == art} for art in ("ppo", "sac")}
    assert len(namen["ppo"]) == 31 and len(namen["sac"]) == 8
    assert "PPO über 31" in APP and "SAC über 8" in APP
    assert set(DATEN["abstimmung"]["netz_erreicht"]) == {f"h{h}_ts{t}_s{s}" for h in (32, 64) for t in (1000, 3000) for s in (11, 12)}
    assert "4 Netz- und Lernschrittwahlen" in APP


def test_abstimmung_hat_die_einstellung_nicht_auf_den_messstarts_gewaehlt():
    a = DATEN["abstimmung"]
    assert a["test_seed"] == W.ABSTIMM_TEST_SEED != DATEN["planer"]["einstellung"]["test_seed"] == W.TEST_SEED
    assert a["seeds"] == [11, 12] and set(a["seeds"]).isdisjoint(int(s) for s in DATEN["planer"]["seeds"])
    n = a["netz_erreicht"]
    gewaehlt = [n["h32_ts1000_s11"], n["h32_ts1000_s12"]]
    assert gewaehlt == [500, 500]
    for andere in ("h32_ts3000", "h64_ts1000"):
        assert [n[andere + "_s11"], n[andere + "_s12"]] == [500, 250]
    assert [n["h64_ts3000_s11"], n["h64_ts3000_s12"]] == gewaehlt
    assert "kommen in einem der beiden Läufe 250 Schritte früher an" in README


def test_81_folgen_und_20_schritte():
    assert P.BLOECKE == 4 and P.LAENGE == 5 and 3 ** P.BLOECKE == 81
    assert N.H == 32 and M.LERNSCHRITTE == 1000 and M.RUNDE == 250


def test_stichprobe_neu_gerechnet():
    """Ein Lauf des Planers bis 250 Schritte, neu gerechnet. Das Lernen läuft auf anderen Rechnern nicht bitgleich, geprüft wird nur die Schwelle."""
    assert DATEN["planer"]["seeds"]["3"][0]["erfolg"] >= M.SCHWELLE
    v = M.lernlauf(3, bis=250, maximum=250)
    assert v[0]["schritte"] == 250
    assert v[0]["erfolg"] >= M.SCHWELLE


def test_gespeichertes_netz_gleich_der_messung():
    e = T.stand_eintrag(1, 3000)
    netz = T.netz(1, 3000)
    assert M.modellfehler(netz) == pytest.approx(e["modellfehler"], abs=2e-4)
    assert W.auswerten(P.Planer(netz))[0] == pytest.approx(e["erfolg"], abs=0.03)


def test_keine_zahl_aus_der_vormessung_im_readme():
    assert not re.search(r"Vormessung", README)


def test_voreingestellter_seed_ist_ein_medianlauf():
    je_seed = dict(zip(C.SEEDS, _erreicht("planer")))
    assert je_seed[C.DEFAULT_SEED] == T.median_schritte(_erreicht("planer")) == 500
    assert je_seed[1] == 750 and "Zufalls-Seed 2" in README
    assert T.stand_eintrag(C.DEFAULT_SEED, C.DEFAULT_STAND)["erfolg"] >= M.SCHWELLE
    assert ev.episode(T.netz(C.DEFAULT_SEED, C.DEFAULT_STAND), C.DEFAULT_START)["erfolg"]
