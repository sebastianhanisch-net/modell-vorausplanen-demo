"""Erst lernen, dann ausprobieren – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Pendel soll aufgeschwungen und oben gehalten werden. Ein kleines Netz lernt aus echten Schritten, wie sich der Zustand ändert; ein Planer probiert
beim Entscheiden alle 81 Zugfolgen aus vier Blöcken in diesem Netz aus, nimmt den ersten Zug der besten und plant neu. Verglichen mit denselben Schritten ohne Modell
(PPO, SAC). Die Lernläufe und Messreihen liegen vorgerechnet in `mvp_daten.json` und `mvp_modelle.npz` (Neuberechnung: `tools/mvp_erzeugen.py`),
das Pendel, die Vorhersage und die Zugfolgen werden live gerechnet.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import mvp_constants as C
import mvp_evaluation as ev
from mvp_messung import SCHWELLE as W_SCHWELLE
import mvp_planer as P
import mvp_tabelle as T
import mvp_welt as W
from mvp_evaluation import ganz, komma, prozent, schritte_text
from mvp_layout import dunkles_design, kopf_css
from mvp_pdf_export import bericht
from mvp_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from mvp_visualization import figur_folgen, figur_horizont, figur_lernkurven, figur_pendel, figur_tiefe, figur_vorhersage, figur_winkel

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Erst lernen, dann ausprobieren – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _episode(seed, stand, startlage):
    return ev.episode(T.netz(seed, stand), startlage)


@st.cache_data(show_spinner=False)
def _vorhersage(seed, stand, startlage, voraus):
    return ev.vorhersage(T.netz(seed, stand), startlage, voraus)


@st.cache_data(show_spinner=False)
def _folgen(seed, stand, startlage):
    return ev.folgen(T.netz(seed, stand), startlage)


st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Erst lernen, dann ausprobieren")

st.markdown(
    """
Ein **Pendel** soll aus dem Hängen nach oben geschwungen und dort gehalten werden. Niemand gibt dem Rechner die Bewegungsgleichung: Ein **kleines Netz** lernt aus echten Schritten, wie sich Winkel und
Drehgeschwindigkeit ändern. Zum Entscheiden **probiert ein Planer alle 81 Zugfolgen aus vier Blöcken im Netz aus**, nimmt den ersten Zug der besten und plant beim nächsten Schritt neu. Verglichen wird mit Verfahren, die
**kein Modell** bauen (PPO und SAC), gezählt in **echten Schritten**.

Weiter unten: die Experimente **Was hält das Netz für die Zukunft?**, **Wie weit soll man vorausschauen?** und **Wie viele echte Schritte kostet es?**, dann **Wo die Annahmen enden**,
**Annahmen und Grenzen** und die **Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Erst lernen, dann ausprobieren", expanded=True):
    st.markdown(
        f"""
1. **Die Welt:** Ein Pendel mit den drei Zügen **links, nichts, rechts** (Drehmoment −2, 0, +2). Beobachtet werden cos θ, sin θ und die Drehgeschwindigkeit ω. θ = 0 heißt oben.
Eine **Episode** hat 200 Schritte zu 0,05 s. **Erfolg** heißt: In den letzten 50 Schritten bleibt der Winkel unter 0,3 rad.
2. **Modell:** Ein Netz mit zwei Schichten zu je 32 Neuronen lernt, wie sich die drei Beobachtungen in einem Schritt ändern. Die **Belohnungsformel kennt der Planer**, sie wird nicht gelernt.
3. **Planer:** Vier Blöcke zu je {P.LAENGE} Schritten, je Block ein Zug: 3⁴ = 81 Zugfolgen, {P.BLOECKE * P.LAENGE} Schritte (1 s) voraus. Er rechnet alle im Netz durch, führt den ersten Zug der günstigsten aus und plant neu.
4. **Lernen und sammeln:** Zuerst {ev.M.RUNDE} Schritte mit Zufallszügen, dann lernt das Netz. Danach {ev.M.RUNDE} Schritte mit dem Planer, wieder lernen, und so weiter. Gezählt werden alle echten Schritte.
5. **Ohne Modell:** PPO und SAC lernen mit denselben drei Zügen direkt, welcher Zug bei welcher Beobachtung gut ist. Beim Entscheiden antwortet dann nur ein Netz.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Modell und Start")
    stand = st.select_slider("Echte Schritte (Stand des Modells)", options=C.STAENDE, key="stand_wahl", format_func=ganz,
                             help="So viele echte Schritte hat das Modell gesehen. Gilt für das Pendel oben und für Experiment 1.")
    seed = st.select_slider("Zufalls-Seed (Lernlauf)", options=C.SEEDS, key="seed_wahl",
                            help="Zehn Lernläufe mit verschiedenen Zufalls-Seeds. Gilt oben, in Experiment 1 und 3.")
    startlage = st.selectbox("Startlage", options=C.STARTLAGEN, key="start_wahl", format_func=C.STARTLAGE_NAMEN.get)
    st.header("⚙️ Experiment 1: Blick voraus")
    voraus = st.select_slider("Schritte voraus", options=C.VORAUS, key="voraus_wahl",
                              help="So weit rechnet das Netz allein mit denselben Zügen wie die wahre Welt.")
    st.header("⚙️ Experiment 2: Vorausschauen")
    tiefe = st.select_slider("Planungstiefe (Blöcke zu 5 Schritten)", options=C.TIEFEN, key="tiefe_wahl",
                             format_func=lambda b: f"{b} ({b * P.LAENGE} Schritte)")
    modell = st.selectbox("Modell", options=C.MODELLE, key="modell_wahl", format_func=C.MODELL_NAMEN.get)

sync_query_params({"stand_wahl": stand, "seed_wahl": seed, "start_wahl": startlage, "voraus_wahl": voraus, "tiefe_wahl": tiefe, "modell_wahl": modell})

daten = T.lade()
erreicht = {art: T.erreicht_alle(art) for art in T.ARTEN}
med = {art: T.median_schritte(erreicht[art]) for art in T.ARTEN}
n_seeds = len(erreicht["planer"])

# --- Ergebnis --------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
eintrag = T.stand_eintrag(seed, stand)
m1, m2, m3 = st.columns(3)
m1.metric("Erfolg auf 100 Teststarts", prozent(eintrag["erfolg"]), delta=f"nach {ganz(stand)} echten Schritten", delta_color="off")
m2.metric("Mittlere Belohnung je Episode", komma(eintrag["belohnung"], 0), delta="näher an 0 ist besser", delta_color="off")
m3.metric("Modellfehler eines Schritts", komma(eintrag["modellfehler"], 3), delta="Fehler auf 2.000 Prüfzuständen", delta_color="off")

with st.spinner("Das Pendel wird gesteuert …"):
    lauf = _episode(seed, stand, startlage)
n_gut = sum(T.stand_eintrag(s, stand)["erfolg"] >= W_SCHWELLE for s in C.SEEDS)
st.caption(f"Das ist ein Lauf (Zufalls-Seed {seed}). Von den {len(C.SEEDS)} Läufen lösen nach {ganz(stand)} echten Schritten {n_gut} die Aufgabe (mindestens 80 % Erfolg).")
links, rechts = st.columns([2, 3])
with links:
    st.plotly_chart(figur_pendel(lauf["theta"], lauf["aktion"]), width="stretch", key="bild_pendel")
with rechts:
    st.plotly_chart(figur_winkel(lauf["theta"]), width="stretch", key="bild_winkel")
    if lauf["erfolg"]:
        st.success(f"Von dieser Startlage aus steht das Pendel in den letzten 50 Schritten oben (Modell nach {ganz(stand)} echten Schritten).")
    else:
        st.warning(f"Von dieser Startlage aus gelingt es nicht: Das Pendel steht am Ende nicht stabil oben (Modell nach {ganz(stand)} echten Schritten).")
st.caption(f"Live gerechnet: je Schritt 81 Zugfolgen im Netz, {C.PENDEL_SCHRITTE} Schritte ab „{C.STARTLAGE_NAMEN[startlage]}“, Zufalls-Seed {seed}.")

st.markdown("## ❓ Kernfrage: Reicht es, die Welt zu lernen und dann auszuprobieren?")
st.markdown(f"**Echte Schritte bis 80 % Erfolg**, Median aus {n_seeds} Läufen:")
k1, k2, k3 = st.columns(3)
n_erreicht = sum(w is not None for w in erreicht["planer"])
zeit = daten["zeit"]
k1.metric("Planer (Modell gelernt)", schritte_text(med["planer"]))
k2.metric("SAC (ohne Modell)", schritte_text(med["sac"]))
k3.metric("PPO (ohne Modell)", schritte_text(med["ppo"]))
kern_art, kern_text = ev.verdict_kern(med["planer"], med["sac"], med["ppo"], n_erreicht, n_seeds,
                                      zeit["entscheidung_ms_je_bloecke"][str(P.BLOECKE)], zeit["politik_netz_ms"])
getattr(st, kern_art)(kern_text)
st.caption("Vergleich nicht gleich gestellt: Der Planer kennt die Belohnungsformel. Die Einstellungen wurden verschieden lang gesucht (siehe Annahmen und Grenzen).")

# Der PDF-Bericht sammelt die Verdikte, die weiter unten entstehen; er wird erst auf Klick erzeugt.
pdf_bereich = st.container()

st.markdown("---")

# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was hält das Netz für die Zukunft?")
st.caption("Regler: echte Schritte (Stand des Modells), Schritte voraus, Startlage.")
fehler_kurve, erster = T.horizont_median(stand)
spaeter = min(T.horizont_median(stand, b)[1] for b in C.BEGINNE)
art1, text1 = ev.verdict_vorhersage(float(fehler_kurve[voraus]), erster, voraus, stand, n_gut, len(C.SEEDS), spaeter)
getattr(st, art1)(text1)
with st.spinner("Das Netz rechnet voraus …"):
    wahr, gedacht = _vorhersage(seed, stand, startlage, voraus)
    bahnen, kosten, beste = _folgen(seed, stand, startlage)
a, b = st.columns(2)
with a:
    st.markdown("**Vorhergesagter gegen wahren Winkel**")
    st.plotly_chart(figur_vorhersage(wahr, gedacht), width="stretch", key="bild_vorhersage")
    st.caption("Der Planer steuert das Pendel wirklich. Dasselbe Netz rechnet allein mit denselben Zügen aus der Startlage weiter.")
with b:
    st.markdown("**Die 81 probierten Folgen am Start**")
    st.plotly_chart(figur_folgen(bahnen, beste), width="stretch", key="bild_folgen")
    st.caption(f"Die Winkel aller 81 Folgen im Netz; hervorgehoben die günstigste (Kosten {komma(float(kosten[beste]), 1)}). Ihr erster Zug wird ausgeführt.")
st.markdown("**Winkelfehler über die Schritte voraus, alle Läufe** (Median über 100 Starts, dann über die Läufe)")
st.plotly_chart(figur_horizont({s: T.horizont_median(s)[0] for s in C.STAENDE}, W.ERFOLG_WINKEL), width="stretch", key="bild_horizont")
st.caption("Vorhersagen ab den Teststarts. Die gestrichelte Linie ist die Schwelle von 0,3 rad. Die Züge sind die, die der Planer mit diesem Modellstand wählt; "
           "jeder Stand hat also seine eigenen Züge.")
st.markdown(f"**Wie weit die Vorhersage trägt, wenn sie später beginnt** (Stand {ganz(stand)} Schritte)")
st.table([{"Vorhersage ab Schritt": b, "Schwelle 0,3 rad im Median nach Schritten": f"{T.horizont_median(stand, b)[1]:g}".replace(".", ","),
           "Winkelfehler nach 20 Schritten (rad)": komma(float(T.horizont_median(stand, b)[0][P.BLOECKE * P.LAENGE]), 2)}
          for b in (0, *C.BEGINNE)])
st.caption("Ab Schritt 0 heißt ab den Teststarts; die späteren Lagen liegen auf denselben Bahnen; bei gelungenen Läufen beim Halten oben oder auf dem Weg dorthin.")

st.markdown("---")

# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie weit soll man vorausschauen?")
st.caption("Regler: Planungstiefe, Modell. Vorgerechnet: 100 Teststarts je Lauf; bei gelerntem Modell zehn Läufe, Punkt = Mittel, Strich = kleinster bis größter Wert.")
tiefen = [b * P.LAENGE for b in C.TIEFEN]
erfolge = ev.erfolge_je_tiefe(modell)
art2, text2 = ev.verdict_tiefe(erfolge, tiefe, modell)
getattr(st, art2)(text2)
mittel_e, spanne_e, mittel_r, spanne_r, namen = {}, {}, {}, {}, {}
for name in C.MODELLE:
    werte = [ev.mittelwerte(T.tiefe_werte(name, b)) for b in C.TIEFEN]
    mittel_e[name], mittel_r[name] = [w[0] for w in werte], [w[1] for w in werte]
    spanne_e[name] = ([w[2] for w in werte], [w[3] for w in werte])
    rs = [[p[1] for p in T.tiefe_werte(name, b)] for b in C.TIEFEN]
    spanne_r[name] = ([min(x) for x in rs], [max(x) for x in rs])
    namen[name] = C.MODELL_NAMEN[name]
a, b = st.columns(2)
with a:
    st.plotly_chart(figur_tiefe(tiefen, mittel_e, spanne_e, namen, "Erfolgsquote", (modell, tiefe * P.LAENGE)), width="stretch", key="bild_tiefe_erfolg")
with b:
    st.plotly_chart(figur_tiefe(tiefen, mittel_r, spanne_r, namen, "mittlere Belohnung je Episode", (modell, tiefe * P.LAENGE)), width="stretch",
                    key="bild_tiefe_belohnung")
hand_e, hand_r = daten["tiefe"]["handregler"]
st.table([{"Schritte voraus": b_ * P.LAENGE, "Zugfolgen": ganz(3 ** b_), "Rechenzeit je Entscheidung (ms)": komma(zeit["entscheidung_ms_je_bloecke"][str(b_)], 2),
           "Erfolg (Mittel)": prozent(mittel_e[modell][i]), "Belohnung (Mittel)": komma(mittel_r[modell][i], 0)} for i, b_ in enumerate(C.TIEFEN)])
st.caption(f"Zum Vergleich ein Regler von Hand mit denselben drei Zügen: Erfolg {prozent(hand_e)}, Belohnung {komma(hand_r, 0)}. "
           "Die Rechenzeit ist auf dem Messrechner gemessen (ein Kern, Rechner nicht leer) und hängt vom Gerät ab.")

st.markdown("---")

# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viele echte Schritte kostet es?")
st.caption("Regler: Zufalls-Seed. Erfolgsquote auf 100 Teststarts über die echten Schritte; Planer alle 250 Schritte, SAC alle 250, PPO nach jedem Stapel von 512 Schritten.")
art3, text3 = ev.verdict_schritte(erreicht["planer"][C.SEEDS.index(seed)], erreicht["sac"][C.SEEDS.index(seed)], erreicht["ppo"][C.SEEDS.index(seed)], seed)
getattr(st, art3)(text3)
kurven, einzeln = {}, {}
x_max = 0
for art in T.ARTEN:
    x, m, lo, hi = T.median_kurve(art)
    kurven[art] = (x, m, lo, hi)
    v = T.verlauf(art, seed)
    einzeln[art] = ([e["schritte"] for e in v], [e["erfolg"] for e in v])
    x_max = max(x_max, max(e["schritte"] for e in v), max(x))
st.plotly_chart(figur_lernkurven(kurven, einzeln, x_max), width="stretch", key="bild_lernkurven")
zeilen = []
for art in T.ARTEN:
    kl, gr, ohne = T.spanne(erreicht[art])
    zeilen.append({"Verfahren": T.NAMEN[art], "Median": schritte_text(med[art]), "kleinster Lauf": schritte_text(kl), "größter Lauf": schritte_text(gr),
                   "Läufe ohne 80 %": ohne, "Läufe": len(erreicht[art])})
st.table(zeilen)
st.caption("„Median“ und „Läufe“ gelten für die Zufalls-Seeds 1 bis 10. Die gestrichelte Linie ist die Schwelle von 80 %. Die Kurven enden, wo alle Läufe zuletzt gemessen wurden.")

st.markdown("---")

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Belohnungsformel vorgegeben** | Ohne Formel müsste das Netz auch die Belohnung lernen; PPO und SAC lernen sie aus Versuchen, der Planer nicht. Dieser Fall ist nicht gemessen. |
| **Drei Züge** | Bei stetigen Zügen lassen sich nicht alle Folgen ausprobieren; dann braucht es eine Suche (etwa über Zufallsfolgen). |
| **Kleiner Zustand** (drei Zahlen) | Die Zahl der Folgen hängt nicht am Zustand, aber ein großer Zustand braucht ein größeres Netz; nicht gemessen. |
| **Ruhige Welt** | Die Welt hat keinen Zufall in der Bewegung. Mit Störungen müsste das Modell Streuung abbilden; das ist hier nicht gebaut. |
| **Kurzer Horizont reicht** | Die Kosten zählen jeden Schritt. Bei einer Belohnung, die erst spät kommt, hilft eine kurze Vorausschau nicht. |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen.** Ein Pendel mit drei Zügen, ohne Störungen. Alle Verfahren werden auf denselben 100 Teststarts gemessen. Der Planer kennt die Belohnungsformel.

**Grenzen.** Das ist kein Nachbau von PETS oder PlaNet: PETS nimmt mehrere Netze und eine Zufallssuche (CEM), PlaNet lernt aus Bildern und sucht ebenfalls mit CEM. Hier sind es ein Netz, die 81 Zugfolgen aus vier Blöcken und der Zustand direkt. Nur dieses Pendel; über andere Aufgaben sagt die Demo nichts.

**Bekannte Probleme und Unsicherheiten.** Die Einstellungen wurden ungleich lang gesucht: PPO über 31 Einstellungen, SAC über 8 (auf den Zufalls-Seeds 11 und 12, die ersten Versuche nur auf 11), der Planer über 4 Netz- und Lernschrittwahlen
und {len(C.TIEFEN)} Planungstiefen (Zufalls-Seeds 11 und 12 bzw. eigene Teststarts), dazu am wahren Modell zwei Aufteilungen mit längeren Blöcken. Die Rechenzeiten gelten für den Messrechner.
"""
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine unbekannte Bewegung $s_{t+1}=f(s_t,u_t)$, die bekannten Kosten $c(s,u)$ und drei Züge. Gesucht: in jedem Schritt ein Zug, so dass die Summe der Kosten klein bleibt.

| Symbol | Bedeutung |
|---|---|
| $\theta, \omega$ | Winkel (0 = oben), Drehgeschwindigkeit |
| $u_t$ | Drehmoment, $u_t\in\{-2,0,2\}$ |
| $s_t$ | Beobachtung $(\cos\theta_t, \sin\theta_t, \omega_t/8)$ |
| $f, \hat f_w$ | wahre Bewegung, Netz mit Gewichten $w$ |
| $c$ | Kosten eines Schritts |
| $H$ | Planungstiefe (Schritte) |
| $L, B$ | Länge eines Blocks, Zahl der Blöcke, $H=LB$ |
| $D$ | gesammelte echte Schritte |

**Bewegung** ($g=10$, $\Delta t=0{,}05$): $\omega_{t+1}=\mathrm{clip}_{[-8,8]}\big(\omega_t+(15\sin\theta_t+3u_t)\,\Delta t\big)$, $\theta_{t+1}=\theta_t+\omega_{t+1}\Delta t$.

**Kosten** (negative Belohnung): $c_t=\theta_t^2+0{,}1\,\omega_t^2+0{,}001\,u_t^2$ mit $\theta_t\in[-\pi,\pi)$.

**Modell lernen:** $\min_w \sum_{(s,u,s')\in D}\big\lVert \hat\Delta_w(s,u)-(s'-s)/\sigma\big\rVert^2$, $\sigma$ die Streuung der Änderungen je Größe; danach $\hat f_w(s,u)=s+\sigma\hat\Delta_w$, (cos, sin) auf Länge 1 gebracht, $\omega/8$ auf $[-1,1]$ begrenzt.

**Planen (Modellvorhersage mit Neuplanung):**
$$u^*_{t:t+H-1}=\arg\min_{u\in\mathcal F}\;\sum_{k=0}^{H-1} c(\hat s_{t+k},u_{t+k}) + c(\hat s_{t+H},0),\qquad \hat s_{t+k+1}=\hat f_w(\hat s_{t+k},u_{t+k}),$$
wobei $\mathcal F$ die $3^B$ Folgen mit je $L$ gleichen Zügen je Block sind. Ausgeführt wird nur $u^*_t$.

**Erfolg** eines Starts: $|\theta_t|<0{,}3$ für alle Schritte $t=151,\dots,200$.

**Literatur.** K. Chua, R. Calandra, R. McAllister, S. Levine: *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*, arXiv 1805.12114 (in Teilen gelesen).
D. Hafner u. a.: *Learning Latent Dynamics for Planning from Pixels*, arXiv 1811.04551 (in Teilen gelesen).
        """
    )

with pdf_bereich:
    zeilen_pdf = [("Stand des Modells (echte Schritte)", ganz(stand)), ("Zufalls-Seed", str(seed)), ("Startlage", C.STARTLAGE_NAMEN[startlage]),
                  ("Erfolg auf 100 Teststarts", prozent(eintrag["erfolg"])), ("Median echte Schritte bis 80 %, Planer", schritte_text(med["planer"])),
                  ("Median SAC", schritte_text(med["sac"])), ("Median PPO", schritte_text(med["ppo"])),
                  ("Planungstiefe (Experiment 2)", f"{tiefe * P.LAENGE} Schritte, {C.MODELL_NAMEN[modell]}")]
    stand_pdf = (stand, seed, startlage, voraus, tiefe, modell)
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("Erst lernen, dann ausprobieren", zeilen_pdf, [kern_text, text1, text2, text3]), stand_pdf)
    if st.session_state.get("pdf", (None, None))[1] == stand_pdf:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="modell-vorausplanen.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
