"""Verdikte (reine Funktionen: Zahlen hinein, (Art, Text) heraus), Zahlformate und die live gerechneten Teile der App."""

from __future__ import annotations

import math

import numpy as np

import mvp_constants as C
import mvp_messung as M
import mvp_planer as P
import mvp_tabelle as T
import mvp_welt as W

M_HORIZONT = 60               # so weit ist der Vorhersagefehler vorgerechnet (Abschnitt „horizont“ in mvp_daten.json)


# ---------------------------------------------------------------- Zahlformate

def komma(x, stellen: int = 1) -> str:
    """Dezimalkomma und Minuszeichen."""
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def ganz(x) -> str:
    """Ganze Zahl mit Tausenderpunkt."""
    return f"{int(round(x)):,}".replace(",", ".")


def prozent(x, stellen: int = 0) -> str:
    return f"{komma(100 * x, stellen)} %"


def schritte_text(x) -> str:
    return "nicht erreicht" if x is None else ganz(x)


# ---------------------------------------------------------------- Verdikte

def verdict_kern(med_planer, med_sac, med_ppo, n_planer: int, n_seeds: int, ms_planer: float, ms_netz: float):
    """Kernfrage: echte Schritte bis 80 % Erfolg (Mediane) und der Preis."""
    preis = (f"Der Preis: je Entscheidung rechnet der Planer {komma(ms_planer, 2)} ms, ein fertiges Netz wie bei SAC oder PPO {komma(ms_netz, 2)} ms, "
             "und die Belohnungsformel ist dem Planer vorgegeben, die beiden anderen lernen sie aus Versuchen. Sind echte Schritte billig (etwa in einem "
             "Simulator) und soll das Entscheiden schnell sein, ist das Verfahren ohne Modell der einfachere Weg.")
    if med_planer is None or n_planer * 2 < n_seeds:
        return "warning", f"**Der Planer erreicht 80 % Erfolg in den meisten Läufen nicht.** {preis}"
    sac = float("inf") if med_sac is None else med_sac
    ppo = float("inf") if med_ppo is None else med_ppo
    kopf = f"**Mit gelerntem Modell reichen im Median {ganz(med_planer)} echte Schritte**"
    if med_planer < sac and med_planer < ppo:
        return "success", f"{kopf}: weniger als bei SAC ({schritte_text(med_sac)}) und PPO ({schritte_text(med_ppo)}). {preis}"
    if med_planer < ppo:
        return "info", f"{kopf}: weniger als bei PPO ({schritte_text(med_ppo)}), aber nicht weniger als bei SAC ({schritte_text(med_sac)}). {preis}"
    return "warning", f"{kopf}: nicht weniger als ohne Modell (SAC {schritte_text(med_sac)}, PPO {schritte_text(med_ppo)}). {preis}"


def verdict_vorhersage(fehler_median: float, erster_median: float, voraus: int, stand: int, n_gut: int, n_laeufe: int, spaeter: float,
                       schwelle: float = W.ERFOLG_WINKEL):
    """Experiment 1: wie weit folgt das Netz der wahren Welt?

    erster_median gilt für Vorhersagen ab den Teststarts; spaeter ist der kleinste Median über die späteren Beginne derselben Bahnen. n_gut von
    n_laeufe Läufen lösen nach diesem Stand die Aufgabe. „Reicht für die Planung“ heißt: alle Läufe lösen sie und die Vorhersage hält auch dort
    länger als die Planung."""
    horizont = M_HORIZONT
    erst = f"im Median erst nach mehr als {horizont} Schritten" if erster_median > horizont else f"im Median ab Schritt {ganz(erster_median)}"
    basis = (f"Modell nach {ganz(stand)} echten Schritten, Vorhersagen ab den Teststarts, Median über die Läufe: nach {voraus} Schritten liegt der "
             f"Winkel im Median {komma(fehler_median, 2)} rad daneben; die Schwelle {komma(schwelle, 1)} rad wird {erst} überschritten. "
             f"Beginnt die Vorhersage später in derselben Episode (Schritt {' oder '.join(map(str, C.BEGINNE))}), dann frühestens ab Schritt "
             f"{ganz(math.floor(spaeter))}.")
    plan = P.BLOECKE * P.LAENGE
    if erster_median <= plan:
        return "warning", f"**Schon innerhalb der {plan} Schritte, die der Planer vorausschaut, läuft das Netz im Median über die Schwelle.** {basis}"
    if n_gut < n_laeufe:
        return "info", (f"**Vom Start aus hält die Vorhersage länger als die {plan} Schritte des Planers, die Aufgabe lösen nach diesem Stand aber "
                        f"nur {n_gut} von {n_laeufe} Läufen.** {basis}")
    if spaeter <= plan:
        return "info", f"**Alle {n_laeufe} Läufe lösen die Aufgabe, obwohl die Vorhersage aus späteren Lagen keine {plan} Schritte hält.** {basis}"
    return "success", f"**Für die Planung reicht das:** Alle {n_laeufe} Läufe lösen die Aufgabe, und der Planer schaut {plan} Schritte voraus. {basis}"


def verdict_tiefe(erfolge: dict, bloecke: int, modell: str):
    """Experiment 2. erfolge: {bloecke: Liste der Erfolgsquoten je Lauf, je Tiefe dieselbe Reihenfolge}. Vergleich der gewählten Tiefe mit der
    besten, getrennt nach Mittelwert und einzelnen Läufen."""
    mittel = {b: float(np.mean(v)) for b, v in erfolge.items()}
    gewaehlt = mittel[bloecke]
    beste_b = max(mittel, key=mittel.get)
    beste = mittel[beste_b]
    erste_gut = next((b for b in sorted(mittel) if mittel[b] >= beste - 0.02), None)
    name = C.MODELL_NAMEN[modell]
    name = name[0].upper() + name[1:]
    kopf = f"{name}, {P.LAENGE * bloecke} Schritte voraus: Erfolg im Mittel {prozent(gewaehlt)}"
    if gewaehlt >= beste - 0.02:
        rest = "" if bloecke == erste_gut else f" Im Mittel hätten schon {P.LAENGE * erste_gut} Schritte genügt."
        return "success", f"**{kopf}.** Beim Erfolg ist das im Mittel so gut wie die beste gemessene Tiefe.{rest}"
    zu_kurz = bloecke < beste_b
    text = (f"**{kopf}.** Die beste Tiefe im Mittel ({P.LAENGE * beste_b} Schritte) kommt auf {prozent(beste)}; "
            f"{'zu kurz geschaut' if zu_kurz else 'länger schauen hilft im Mittel nicht'}.")
    n = len(erfolge[bloecke])
    if n > 1:
        schlechter = sum(g < b - 1e-9 for g, b in zip(erfolge[bloecke], erfolge[beste_b]))
        besser = sum(g > b + 1e-9 for g, b in zip(erfolge[bloecke], erfolge[beste_b]))
        text += (f" Einzeln gezählt schneiden mit dieser Tiefe von den {n} Läufen {schlechter} schlechter und {besser} besser ab als mit "
                 f"{P.LAENGE * beste_b} Schritten.")
    return "warning", text


def verdict_schritte(planer, sac, ppo, seed: int):
    """Experiment 3, ein Zufalls-Seed."""
    werte = f"Planer {schritte_text(planer)}, SAC {schritte_text(sac)}, PPO {schritte_text(ppo)} echte Schritte bis 80 % Erfolg"
    kopf = f"**Zufalls-Seed {seed}:** {werte}."
    if planer is None:
        return "warning", f"{kopf} Der Planer kommt in diesem Lauf nicht auf 80 %."
    andere = [x for x in (sac, ppo) if x is not None]
    if andere and planer >= min(andere):
        return "info", f"{kopf} Hier braucht ein Verfahren ohne Modell nicht mehr Schritte als der Planer."
    return "success", f"{kopf} In diesem Lauf braucht der Planer am wenigsten."


# ---------------------------------------------------------------- live gerechnet

def episode(netz, startlage: str, schritte: int = C.PENDEL_SCHRITTE, bloecke: int = P.BLOECKE):
    """Ein Pendel ab der Startlage, gesteuert vom Planer mit dem gegebenen Modell, in der wahren Welt."""
    th, om = C.STARTWERTE[startlage]
    lauf = W.fahre(P.Planer(netz, bloecke), np.array([th]), np.array([om]), schritte)
    erfolg = bool(W.erfolg_je_start(lauf["theta"])[0]) if schritte >= W.T_EP else None
    return {"theta": lauf["theta"][:, 0], "omega": lauf["omega"][:, 0], "aktion": lauf["aktion"][:, 0],
            "belohnung": float(lauf["belohnung"].sum()), "erfolg": erfolg}


def vorhersage(netz, startlage: str, voraus: int):
    """Wahre Bahn (vom Planer mit diesem Modell gesteuert) und die Bahn, die das Modell mit denselben Zügen allein rechnet."""
    th, om = C.STARTWERTE[startlage]
    lauf = episode(netz, startlage, voraus)
    gedacht = M.offene_vorhersage(netz, np.array([th]), np.array([om]), lauf["aktion"][:, None])[:, 0]
    return W.winkel(lauf["theta"]), gedacht


def folgen(netz, startlage: str):
    """Alle 81 Zugfolgen ab der Startlage im Modell (Winkelverläufe), Nummer der besten."""
    th, om = C.STARTWERTE[startlage]
    obs = W.beobachtung(np.array([th]), np.array([om]))[0]
    bahnen, kosten, beste = P.probierte_folgen(netz, obs)
    return bahnen, kosten, beste


def mittelwerte(paare):
    """[(erfolg, belohnung)] -> (mittlerer Erfolg, mittlere Belohnung, kleinster, größter Erfolg)."""
    e = [p[0] for p in paare]
    r = [p[1] for p in paare]
    return float(np.mean(e)), float(np.mean(r)), float(min(e)), float(max(e))


def erfolge_je_tiefe(modell: str) -> dict:
    return {b: [p[0] for p in T.tiefe_werte(modell, b)] for b in C.TIEFEN}
