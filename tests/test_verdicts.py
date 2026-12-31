"""Verdikte als reine Funktionen: jede Verzweigung an gesetzten Werten, mit den Zahlen im Text."""

import mvp_evaluation as ev


def test_zahlformate():
    assert ev.komma(-1.25, 2) == "−1,25"
    assert ev.ganz(3584) == "3.584"
    assert ev.prozent(0.834, 1) == "83,4 %"
    assert ev.schritte_text(None) == "nicht erreicht"


def test_kern_weniger_als_beide():
    art, text = ev.verdict_kern(500, 1000, 4000, 10, 10, 1.25, 0.05)
    assert art == "success"
    assert "im Median 500 echte Schritte" in text and "SAC (1.000)" in text and "PPO (4.000)" in text
    assert "1,25 ms" in text and "0,05 ms" in text and "Belohnungsformel" in text


def test_kern_nur_weniger_als_ppo():
    art, text = ev.verdict_kern(1000, 1000, 4000, 10, 10, 1.0, 0.1)
    assert art == "info" and "nicht weniger als bei SAC (1.000)" in text


def test_kern_nicht_weniger():
    art, text = ev.verdict_kern(5000, 1000, 4000, 10, 10, 1.0, 0.1)
    assert art == "warning" and "nicht weniger als ohne Modell" in text


def test_kern_ohne_erfolg():
    assert ev.verdict_kern(None, 1000, 4000, 0, 10, 1.0, 0.1)[0] == "warning"
    assert ev.verdict_kern(500, 1000, 4000, 4, 10, 1.0, 0.1)[0] == "warning"
    assert ev.verdict_kern(500, None, None, 10, 10, 1.0, 0.1)[0] == "success"


def test_vorhersage_reicht_oder_nicht():
    art, text = ev.verdict_vorhersage(0.05, 45.0, 20, 3000, 10, 10, 29.5)
    assert art == "success" and "ab Schritt 45" in text and "0,05 rad" in text and "nach 3.000 echten" in text
    assert "Für die Planung reicht das" in text and "ab den Teststarts" in text and "Schritt 50 oder 100" in text and "frühestens ab Schritt 29" in text
    art, text = ev.verdict_vorhersage(0.6, 12.0, 20, 250, 4, 10, 8.0)
    assert art == "warning" and "ab Schritt 12" in text and "reicht das" not in text
    art, text = ev.verdict_vorhersage(0.05, 61.0, 60, 3000, 10, 10, 29.0)
    assert "erst nach mehr als 60 Schritten" in text
    assert ev.verdict_vorhersage(0.1, 20.0, 20, 500, 10, 10, 30.0)[0] == "warning"      # genau am Ende der Planung reicht nicht


def test_vorhersage_ohne_geloeste_aufgabe_keine_erfolgsaussage():
    """Vorhersage länger als die Planung, aber nicht alle Läufe lösen die Aufgabe: keine Aussage „reicht für die Planung“."""
    art, text = ev.verdict_vorhersage(0.05, 25.0, 20, 250, 4, 10, 18.0)
    assert art == "info" and "nur 4 von 10 Läufen" in text and "reicht das" not in text
    art, text = ev.verdict_vorhersage(0.05, 36.0, 20, 500, 10, 10, 18.0)
    assert art == "info" and "keine 20 Schritte hält" in text and "reicht das" not in text


def test_tiefe():
    erfolge = {1: [0.2, 0.2], 2: [0.9, 0.9], 3: [1.0, 1.0], 4: [1.0, 0.98]}
    art, text = ev.verdict_tiefe(erfolge, 4, "wahr")
    assert art == "success" and "schon 15 Schritte genügt" in text and "Beim Erfolg" in text
    art, text = ev.verdict_tiefe(erfolge, 3, "wahr")
    assert art == "success" and "genügt" not in text
    art, text = ev.verdict_tiefe(erfolge, 1, "wahr")
    assert art == "warning" and "zu kurz geschaut" in text and "20 %" in text
    art, text = ev.verdict_tiefe({1: [1.0], 2: [0.5]}, 2, "wahr")
    assert art == "warning" and "länger schauen hilft im Mittel nicht" in text and "Einzeln gezählt" not in text


def test_tiefe_trennt_mittelwert_und_einzelne_laeufe():
    """Die kürzere Tiefe ist im Mittel besser, obwohl die längere in mehr Läufen besser ist."""
    erfolge = {1: [0.2] * 4, 2: [0.9, 0.9, 0.9, 0.9], 3: [1.0, 1.0, 1.0, 0.0]}
    art, text = ev.verdict_tiefe(erfolge, 3, "gelernt500")
    assert art == "warning" and "länger schauen hilft im Mittel nicht" in text
    assert "von den 4 Läufen 1 schlechter und 3 besser ab als mit 10 Schritten" in text


def test_schritte():
    assert ev.verdict_schritte(500, 1000, 3000, 3)[0] == "success"
    assert ev.verdict_schritte(1000, 750, 3000, 3)[0] == "info"
    assert ev.verdict_schritte(None, 750, 3000, 3)[0] == "warning"
    assert ev.verdict_schritte(500, None, None, 3)[0] == "success"
    text = ev.verdict_schritte(500, 1000, 3000, 3)[1]
    assert "Zufalls-Seed 3" in text and "Planer 500" in text and "SAC 1.000" in text and "PPO 3.000" in text
