# Erst lernen, dann ausprobieren – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-modell-vorausplanen-demo.streamlit.app/)**

Stück 1 der Konzeptreihe „Planen mit Modell“. Die Wurzel der Reihe ist die Tabelle, die sich Übergänge merkt (`dyna-q-demo`): Beim Pendel sind die Zustände Zahlen, eine Tabelle müsste sie in Stufen
zerlegen. Hier lernt stattdessen ein kleines Netz, wie sich der Zustand ändert, und ein Planer probiert beim Entscheiden alle 81 Zugfolgen aus vier Blöcken in diesem Netz aus. Das Schwesterstück `dreamer-pendel-demo`
benutzt dieselbe Welt, sucht beim Entscheiden aber nicht. Die Stücke der Regelungsreihe zur vorausschauenden Regelung mit bekanntem Modell und `modell-dann-lqr-demo` (lineares Modell schätzen, Regel
ausrechnen) sind nur Nachbarn: Dort passt die Modellklasse (bis auf einen Gegenfall mit sättigendem Antrieb) genau, hier nicht.

## Warum dieses Problem

Wer die Bewegungsgleichung nicht kennt, kann eine Regel aus vielen Versuchen direkt lernen, oder zuerst lernen, wie die Welt antwortet, und dann beim Entscheiden vorausschauen. Die Frage ist, **wie viele
echte Versuche** der zweite Weg kostet und was er dafür verlangt.

## Kernfrage

Reichen mit gelerntem Modell weniger echte Schritte als ohne Modell, und was ist der Preis?

## Modell

* **Welt (Pendel):** Winkel θ (0 = oben), Drehgeschwindigkeit ω mit |ω| ≤ 8, drei Züge Drehmoment −2, 0, +2, Takt 0,05 s, g = 10, ω' = ω + (15 sin θ + 3u)·0,05, θ' = θ + ω'·0,05. Keine Störung.
* **Beobachtung:** (cos θ, sin θ, ω/8). **Belohnung:** −(θ² + 0,1 ω² + 0,001 u²) mit θ in [−π, π). Episode: 200 Schritte.
* **Erfolg:** |θ| < 0,3 in jedem Schritt 151 bis 200. Gemessen als Anteil von 100 Teststarts (Zufalls-Seed 1000).
* **Echte Schritte bis 80 %:** erste Auswertung mit mindestens 80 % Erfolg, Auswertung alle 250 Schritte (PPO: nach jedem Stapel von 512 Schritten).

Die Formeln stehen im 📐-Expander der App.

## Methodik

| Baustein | Inhalt |
|---|---|
| Netz | Eingang (cos, sin, ω/8, u/2), zwei Schichten zu je 32 Neuronen, Ausgang: Änderung der Beobachtung; 1.000 Lernschritte (Adam) je Runde; in reinem numpy |
| Planer | Vier Blöcke zu je 5 Schritten, je Block ein Zug: 81 Folgen, 1 s voraus; erster Zug der günstigsten Folge, dann neu planen. Die **Belohnungsformel ist vorgegeben** |
| Lernschleife | 250 Zufallsschritte, Netz lernen, dann je 250 Schritte mit dem Planer sammeln und neu lernen |
| Ohne Modell | PPO (vier Umgebungen, Stapel von 512 Schritten) und SAC in PyTorch mit denselben drei Zügen (`tools/ohne_modell.py`) |
| Zufall | SplitMix64 für Welt, Starts, Planer-Lernlauf; beim Lernen von PPO und SAC stammen Gewichte, Zugwahl und Stapel von PyTorch |

Netzgröße und Lernschritte (32 Neuronen, 1.000 Schritte) stammen aus der Vorarbeit. Eine Gegenprobe mit vier Wahlen auf den Zufalls-Seeds 11 und 12 und eigenen Teststarts zeigt: Zwei größere Varianten (3.000 Lernschritte oder 64 Neuronen) kommen in einem der beiden Läufe 250 Schritte früher an; die kleinere Einstellung blieb. Gemessen wird auf den Zufalls-Seeds 1 bis 10 und den Teststarts von Zufalls-Seed 1000. Die Messreihen liegen
in `mvp_daten.json`, die Modellstände in `mvp_modelle.npz` (`tools/mvp_erzeugen.py`, mit `--check`); Pendel, Vorhersage und Zugfolgen rechnet die App live.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen werden von `tests/test_claims.py` aus `mvp_daten.json` nachgerechnet.

| Frage | Befund |
|---|---|
| Wie viele echte Schritte braucht der Planer? | Median 500 echte Schritte (zehn Läufe, zwischen 250 und 1.000), alle Läufe erreichen 80 % |
| Ohne Modell? | SAC im Median 1.250 (zwischen 750 und 3.000), PPO im Median 4.608 (zwischen 3.072 und 6.144) |
| Wie gut ist das Modell nach wenigen Schritten? | Erfolg im Mittel über die zehn Läufe: 52 % nach 250 Schritten (4 Läufe ab 80 %), 79 % nach 500 (7 Läufe), 99 % nach 3.000 (alle 10) |
| Wie weit soll man vorausschauen? (wahres Modell) | 5 Schritte reichen nicht (13 % Erfolg), 10 Schritte 96 %, 15 bis 25 Schritte 100 %; bei 30 Schritten 99 % und schlechtere Belohnung |
| Und mit dem gelernten Modell nach 500 Schritten? | Länger schauen hilft nicht durchgängig: im Mittel 89 % bei 10, 79 % bei 20 und 76 % bei 30 Schritten, weil zwei Läufe einbrechen (bei 20 Schritten auf 0 % und 43 %); die anderen acht werden mit 20 und mit 30 Schritten besser |
| Und nach 3.000 Schritten? | 20 Schritte voraus: 99 % |
| Wie weit trägt die Vorhersage des Netzes? (Median über die Läufe) | Ab den Teststarts überschreitet der Winkelfehler 0,3 rad nach 500 Schritten Erfahrung im Median ab Schritt 35,5 (nach 20 Schritten 0,06 rad), nach 3.000 ab 37,5. Beginnt die Vorhersage später in derselben Episode (Schritt 50 oder 100), dann bei 500 ab 21 bzw. 18 (nach 20 Schritten 0,31 bzw. 0,44 rad), bei 3.000 ab 29,5 bzw. 31 |
| Geht es ohne Lernen? | Ein Regler von Hand mit denselben drei Zügen schafft auf den 100 Teststarts 100 % |

Voreingestellt ist in der App der Zufalls-Seed 2: Er erreicht 80 % nach 500 Schritten, so wie der Median der Läufe (Seed 1 braucht 750).

## Befunde und Korrekturen gegenüber dem Plan

* **Zehn Läufe statt drei.** Der Median des Planers liegt bei 500 echten Schritten; einzelne Läufe brauchen 250 bis 1.000.
* **Längeres Vorausschauen kann mit dem gelernten Modell nach 500 Schritten einzelne Läufe zum Scheitern bringen** (2 von 10): Der Mittelwert sinkt dadurch, die anderen acht Läufe gewinnen. Im Plan war das nicht vorgemessen; die Erklärung, dass sich Fehler des Netzes aufsummieren, liegt nahe, ist aber nicht eigens geprüft.
* **Ein Lauf bleibt nicht gut:** Zufalls-Seed 10 erreicht 80 % schon nach 250 Schritten, fällt später unter 50 % und steht bei 3.000 Schritten wieder bei 91 %. Mehr Daten machen den Planer nicht in jedem Lauf besser.
* **Ein einfacher Regler löst die Aufgabe auch.** Das Pendel ist ein Lehrbeispiel; die Demo zeigt das Verfahren, nicht, dass man es hier braucht.

## Ehrliche Grenzen

* **Der Vergleich ist nicht gleich gestellt:** Der Planer kennt die Belohnungsformel, PPO und SAC lernen sie aus Versuchen.
* **Die Einstellungen wurden ungleich lang gesucht:** PPO über 31, SAC über 8 (Zufalls-Seeds 11 und 12, die ersten Versuche nur auf 11), der Planer über 4 Netz- und Lernschrittwahlen und sechs Planungstiefen, dazu am wahren Modell zwei Aufteilungen mit längeren Blöcken.
* **Der Planer sucht bei jeder Entscheidung neu,** ein fertiges Netz rechnet nur einmal vorwärts. Sind echte Schritte billig (Simulator) und soll das Entscheiden schnell sein, ist ein Verfahren ohne Modell der einfachere Weg.
* **Kein PETS und kein PlaNet:** PETS nimmt mehrere Netze und eine Zufallssuche (CEM), PlaNet lernt aus Bildern und sucht ebenfalls mit CEM. Hier sind es ein Netz, die 81 Zugfolgen aus vier Blöcken und der Zustand direkt. Nur dieses Pendel.

## Verifikation

* **Kern:** Bewegung und Belohnung gegen Handrechnung, Netzgradient gegen finite Differenzen, Planer gegen die vollständige Aufzählung aller Folgen mit `itertools`, Erfolg gegen eine Schleife.
* **Randfälle:** ein Pendel, ein Block, Gleichstände, knapp über und unter der Schwelle, nie erreicht.
* **Verdikte** als reine Funktionen, **Presets**, **Layout**, **AppTest** (jedes Preset, jeder Regler am Rand, Permalink, PDF erst auf Klick), **Footer**, Laufzeit-Importe, Modul-Frische.
* `python tools/mvp_erzeugen.py --check` rechnet die Messreihen neu und vergleicht mit Toleranz.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `mvp_welt.py`, `mvp_rng.py` | Pendel, SplitMix64 |
| `mvp_netz.py` | Netz mit Lernschritt |
| `mvp_planer.py` | Planer über alle Block-Zugfolgen |
| `mvp_messung.py` | Lernschleife und Messgrößen |
| `mvp_tabelle.py` | Zugriff auf die gespeicherten Reihen |
| `mvp_evaluation.py` | Verdikte und live gerechnete Teile |
| `mvp_constants.py`, `mvp_presets.py`, `mvp_layout.py`, `mvp_visualization.py`, `mvp_pdf_export.py` | Regler, Permalink, Kopf, Abbildungen, PDF |
| `mvp_daten.json`, `mvp_modelle.npz` | Messreihen und Modellstände |
| `tools/mvp_erzeugen.py`, `tools/ohne_modell.py`, `tools/abstimmung_vorarbeit.txt` | Messung neu rechnen; PPO/SAC (PyTorch); Protokoll der Einstellungssuche |
| `modul_frisch.py` | Neu laden nach einem Update |
| `tests/` | siehe oben |

## Bewusst nicht umgesetzt

Ensemble aus mehreren Netzen, Zufallssuche oder CEM statt aller Folgen, gelernte Belohnung, Störungen in der Welt, andere Aufgaben.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy; PyTorch nur in `tools/` zum Neurechnen der Vergleiche.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
