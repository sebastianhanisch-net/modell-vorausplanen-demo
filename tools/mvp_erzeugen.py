"""Erzeugt `mvp_daten.json` (alle vorgerechneten Messreihen) und `mvp_modelle.npz` (Modellstände) bzw. prüft sie.

    python tools/mvp_erzeugen.py                         # alles rechnen und schreiben
    python tools/mvp_erzeugen.py --nur planer tiefe      # nur diese Abschnitte
    python tools/mvp_erzeugen.py --jobs 6                # so viele Rechenprozesse nebeneinander
    python tools/mvp_erzeugen.py --check [--nur ...]     # neu rechnen und mit den Dateien vergleichen (mit Toleranz)

Abschnitte: abstimmung, planer, tiefe, horizont, ppo, sac, zeit. „planer“ schreibt auch die Modellstände; „tiefe“ und „horizont“ brauchen sie.
„ppo“ und „sac“ brauchen PyTorch (Umgebungsvariable TORCH_PYTHON oder ../_venvs/torch); ohne PyTorch werden sie übersprungen.
„zeit“ misst Rechenzeiten und wird bei --check nicht verglichen. Ein BLAS-Thread je Prozess."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import numpy as np  # noqa: E402

import mvp_messung as M  # noqa: E402
import mvp_netz as N  # noqa: E402
import mvp_planer as P  # noqa: E402
import mvp_welt as W  # noqa: E402

DATEN = WURZEL / "mvp_daten.json"
MODELLE = WURZEL / "mvp_modelle.npz"
SEEDS = tuple(range(1, 11))                                  # Zufalls-Seeds der Messung
ABSTIMM_SEEDS = (11, 12)                                     # Zufalls-Seeds der Wahl der Einstellungen
STAENDE = (250, 500, 750, 1000, 1500, 2000, 3000)            # gespeicherte Modellstände (echte Schritte)
TIEFEN = (1, 2, 3, 4, 5, 6)                                  # Blöcke zu je 5 Schritten
TIEFE_STAENDE = (500, 3000)
HORIZONT = 60
BEGINNE = (50, 100)                                          # spätere Vorhersage-Beginne (Schritt der Episode)
ABSCHNITTE = ("abstimmung", "planer", "tiefe", "horizont", "ppo", "sac", "zeit")


def lade_modelle() -> dict:
    with np.load(MODELLE) as z:
        return {k: z[k] for k in z.files}


def netz_aus(modelle: dict, seed: int, stand: int) -> N.Netz:
    vor = f"s{seed}_n{stand}_"
    return N.Netz.aus_gewichten({k[len(vor):]: v for k, v in modelle.items() if k.startswith(vor)})


# ---------------------------------------------------------------- Arbeitsschritte (für die Prozesse)

def _planer_lauf(seed):
    gespeichert = {}

    def merke(schritte, gewichte):
        if schritte in STAENDE:
            for name, w in gewichte.items():
                gespeichert[f"s{seed}_n{schritte}_{name}"] = w

    t = time.time()
    verlauf = M.lernlauf(seed, merke=merke)
    print(f"planer Seed {seed}: erreicht {M.erreicht_bei(verlauf)}, {time.time() - t:.0f} s", flush=True)
    return seed, verlauf, gespeichert


def _abstimm_lauf(auftrag):
    h, ts, seed = auftrag
    v = M.lernlauf(seed, W.ABSTIMM_TEST_SEED, bis=750, maximum=2000, h=h, lernschritte=ts)
    return f"h{h}_ts{ts}_s{seed}", M.erreicht_bei(v)


def _tiefe_wahr(bloecke):
    return bloecke, M.tiefenpunkt(N.wahres_modell, bloecke)


def _tiefe_wahr_abstimmung(bloecke):
    return bloecke, M.tiefenpunkt(N.wahres_modell, bloecke, W.ABSTIMM_TEST_SEED)


def _tiefe_gelernt(auftrag):
    stand, seed, bloecke = auftrag
    return auftrag, M.tiefenpunkt(netz_aus(lade_modelle(), seed, stand), bloecke)


def _horizont(auftrag):
    stand, seed = auftrag
    je_beginn = M.horizontfehler_je_beginn(netz_aus(lade_modelle(), seed, stand), (0, *BEGINNE), schritte=HORIZONT)
    return auftrag, {b: {"median_fehler": [round(float(x), 5) for x in med], "erster_ueber_schwelle": erster} for b, (med, erster) in je_beginn.items()}


# ---------------------------------------------------------------- Abschnitte

def abschnitt_abstimmung(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        netze = dict(pool.map(_abstimm_lauf, [(h, ts, s) for h in (32, 64) for ts in (1000, 3000) for s in ABSTIMM_SEEDS]))
        tiefe = {str(b): list(e) for b, e in pool.map(_tiefe_wahr_abstimmung, TIEFEN)}
    return {"test_seed": W.ABSTIMM_TEST_SEED, "seeds": list(ABSTIMM_SEEDS), "netz_erreicht": netze, "tiefe_wahr": tiefe}


def abschnitt_planer(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        ergebnisse = list(pool.map(_planer_lauf, SEEDS))
    verlaeufe, gewichte = {}, {}
    for seed, verlauf, g in ergebnisse:
        verlaeufe[str(seed)] = verlauf
        gewichte.update(g)
    return {"einstellung": {"h": N.H, "lernschritte": M.LERNSCHRITTE, "runde": M.RUNDE, "bloecke": P.BLOECKE, "laenge": P.LAENGE,
                            "test_seed": W.TEST_SEED}, "seeds": verlaeufe}, gewichte


def abschnitt_tiefe(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        wahr = {str(b): list(e) for b, e in pool.map(_tiefe_wahr, TIEFEN)}
        gelernt = {str(st): {str(s): {} for s in SEEDS} for st in TIEFE_STAENDE}
        for (st, s, b), e in pool.map(_tiefe_gelernt, [(st, s, b) for st in TIEFE_STAENDE for s in SEEDS for b in TIEFEN]):
            gelernt[str(st)][str(s)][str(b)] = list(e)
    hand = W.auswerten(W.Handregler())[:2]
    zufall = W.auswerten(W.Zufall())[:2]
    return {"bloecke": list(TIEFEN), "laenge": P.LAENGE, "wahr": wahr, "gelernt": gelernt, "handregler": list(hand), "zufall": list(zufall)}


def abschnitt_horizont(jobs):
    """staende: Vorhersagen ab den Teststarts; beginn: ab späteren Schritten derselben Bahnen."""
    out = {str(st): {} for st in STAENDE}
    spaeter = {str(b): {str(st): {} for st in STAENDE} for b in BEGINNE}
    with ProcessPoolExecutor(jobs) as pool:
        for (st, s), je_beginn in pool.map(_horizont, [(st, s) for st in STAENDE for s in SEEDS]):
            out[str(st)][str(s)] = je_beginn[0]
            for b in BEGINNE:
                spaeter[str(b)][str(st)][str(s)] = je_beginn[b]
    return {"schritte": HORIZONT, "schwelle": W.ERFOLG_WINKEL, "staende": out, "beginn": spaeter}


def torch_python() -> str | None:
    p = os.environ.get("TORCH_PYTHON")
    if p:
        return p
    for kandidat in (WURZEL.parent / "_venvs" / "torch" / "Scripts" / "python.exe", WURZEL.parent / "_venvs" / "torch" / "bin" / "python"):
        if kandidat.exists():
            return str(kandidat)
    return None


def abschnitt_ohne_modell(art, jobs):
    py = torch_python()
    if py is None:
        print(f"{art}: PyTorch nicht gefunden, übersprungen", flush=True)
        return None
    with tempfile.TemporaryDirectory() as ordner:
        def lauf(seed):
            ziel = Path(ordner) / f"{art}_{seed}.json"
            subprocess.run([py, "-X", "utf8", "-B", str(WURZEL / "tools" / "ohne_modell.py"), art, str(seed), str(ziel)], check=True)
            return str(seed), json.loads(ziel.read_text(encoding="utf-8"))

        with ThreadPoolExecutor(jobs) as pool:
            ergebnisse = dict(pool.map(lauf, SEEDS))
    return {"seeds": {s: e["punkte"] for s, e in ergebnisse.items()}, "sekunden": {s: e["sekunden"] for s, e in ergebnisse.items()}}


def abschnitt_zeit():
    """Rechenzeit je Entscheidung (ein Zustand, ein Thread) und je Lernlauf auf diesem Rechner."""
    modelle = lade_modelle()
    netz = netz_aus(modelle, 1, 3000)
    je_tiefe = {str(b): round(M.entscheidungszeit(netz, 100, b), 4) for b in TIEFEN}
    t = time.perf_counter()
    M.lernlauf(1, bis=1000, maximum=1000)
    lauf = time.perf_counter() - t
    rng = np.random.default_rng(0)
    w = [(rng.standard_normal((a, b)).astype(np.float32), np.zeros(b, np.float32)) for a, b in ((3, 128), (128, 128), (128, 3))]
    obs = W.beobachtung(np.array([2.5]), np.array([0.3]))
    t = time.perf_counter()
    for _ in range(2000):
        x = obs
        for gew, v in w[:-1]:
            x = np.tanh(x @ gew + v)
        (x @ w[-1][0] + w[-1][1]).argmax(1)
    politik = (time.perf_counter() - t) / 2000 * 1000
    return {"entscheidung_ms_je_bloecke": je_tiefe, "politik_netz_ms": round(politik, 4), "planer_lernlauf_1000_schritte_s": round(lauf, 1)}


# ---------------------------------------------------------------- Vergleich

def vergleiche(neu, alt, pfad, fehler, rel=0.05, absolut=0.035):
    """Zahlen mit Toleranz (Rundung von BLAS und C-Bibliothek), Struktur exakt."""
    if isinstance(alt, dict):
        if not isinstance(neu, dict) or set(neu) != set(alt):
            fehler.append(f"{pfad}: andere Schlüssel")
            return
        for k in alt:
            vergleiche(neu[k], alt[k], f"{pfad}/{k}", fehler)
    elif isinstance(alt, list):
        if not isinstance(neu, list) or len(neu) != len(alt):
            fehler.append(f"{pfad}: andere Länge")
            return
        for i, (a, b) in enumerate(zip(neu, alt)):
            vergleiche(a, b, f"{pfad}[{i}]", fehler)
    elif isinstance(alt, float):
        if not isinstance(neu, (int, float)) or not math.isclose(neu, alt, rel_tol=rel, abs_tol=absolut):
            fehler.append(f"{pfad}: {neu} statt {alt}")
    elif neu != alt:
        fehler.append(f"{pfad}: {neu!r} statt {alt!r}")


def lies_daten() -> dict:
    return json.loads(DATEN.read_text(encoding="utf-8")) if DATEN.exists() else {}


def schreibe_daten(daten: dict) -> None:
    DATEN.write_text(json.dumps(daten, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--nur", nargs="+", choices=ABSCHNITTE)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    namen = a.nur or list(ABSCHNITTE)
    daten, fehler = lies_daten(), []
    for name in namen:
        t = time.perf_counter()
        gewichte = None
        if name == "abstimmung":
            neu = abschnitt_abstimmung(a.jobs)
        elif name == "planer":
            neu, gewichte = abschnitt_planer(a.jobs)
        elif name == "tiefe":
            neu = abschnitt_tiefe(a.jobs)
        elif name == "horizont":
            neu = abschnitt_horizont(a.jobs)
        elif name in ("ppo", "sac"):
            neu = abschnitt_ohne_modell(name, a.jobs)
            if neu is None:
                continue
        elif a.check:
            print("zeit: wird nicht verglichen")
            continue
        else:
            neu = abschnitt_zeit()
        neu = json.loads(json.dumps(neu))
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        if a.check:
            alt = daten.get(name)
            if name in ("ppo", "sac"):
                neu, alt = neu["seeds"], alt["seeds"]
            vergleiche(neu, alt, name, fehler)
            if gewichte is not None:
                gespeichert = lade_modelle()
                for k, v in gewichte.items():
                    if k not in gespeichert or not np.allclose(v, gespeichert[k], rtol=1e-2, atol=1e-3):
                        fehler.append(f"Modell {k}")
        else:
            daten = lies_daten()
            daten[name] = neu
            schreibe_daten(daten)
            if gewichte is not None:
                np.savez_compressed(MODELLE, **gewichte)
    for f in fehler[:40]:
        print("FEHLER", f)
    print(f"GESAMT: {len(fehler)} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
