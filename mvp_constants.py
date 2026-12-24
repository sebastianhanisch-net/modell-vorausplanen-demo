"""Konstanten: Regler-Werte, feste Annahmen, Startlagen, Presets und Farben."""

import math

import mvp_planer as P

STAENDE = (250, 500, 750, 1000, 1500, 2000, 3000)      # gespeicherte Modellstände (echte Schritte bis dahin)
BEGINNE = (50, 100)                                    # spätere Vorhersage-Beginne (Schritt der Episode), vorgerechnet
DEFAULT_STAND = 500
SEEDS = tuple(range(1, 11))                            # Zufalls-Seeds der Lernläufe
DEFAULT_SEED = 2                                       # ein Lauf, der wie der Median nach 500 Schritten 80 % erreicht (Seed 1 braucht 750)
VORAUS = (5, 10, 20, 30, 40, 60)                       # Schritte voraus in Experiment 1
DEFAULT_VORAUS = 20
TIEFEN = (1, 2, 3, 4, 5, 6)                            # Blöcke zu je 5 Schritten
DEFAULT_TIEFE = P.BLOECKE
MODELLE = ("gelernt500", "gelernt3000", "wahr")
MODELL_NAMEN = {"gelernt500": "gelernt, nach 500 echten Schritten", "gelernt3000": "gelernt, nach 3000 echten Schritten",
                "wahr": "wahres Modell (zum Vergleich)"}
DEFAULT_MODELL = "gelernt500"

STARTLAGEN = ("haengend", "waagrecht", "schwingend", "fastoben")
STARTLAGE_NAMEN = {"haengend": "hängt unten, in Ruhe", "waagrecht": "waagrecht, in Ruhe", "schwingend": "unten, schwingt",
                   "fastoben": "schräg oben, in Ruhe"}
STARTWERTE = {"haengend": (math.pi, 0.0), "waagrecht": (math.pi / 2, 0.0), "schwingend": (-2.6, 1.0), "fastoben": (0.6, 0.0)}
DEFAULT_START = "haengend"

PENDEL_SCHRITTE = 200          # Länge der gezeigten Episode (10 s)
BILDER_JE = 4                  # jedes vierte Zeitbild im Film

COLOR_PLANER = "#2F6B65"
COLOR_SAC = "#c0564b"
COLOR_PPO = "#4c78a8"
COLOR_WAHR = "#9b7fd1"
COLOR_GEDACHT = "#d99a3d"
COLOR_FOLGEN = "rgba(150,150,150,0.35)"
COLOR_BAND = "rgba(47,107,101,0.14)"
FARBEN_STAENDE = {250: "#c0564b", 500: "#d99a3d", 750: "#b5a642", 1000: "#6aa84f", 1500: "#2F6B65", 2000: "#4c78a8", 3000: "#9b7fd1"}

PRESETS = {
    "Nach 500 echten Schritten (Voreinstellung)": {},
    "Nur 250 Zufallsschritte": {"stand": 250},
    "Nach 3000 Schritten": {"stand": 3000},
    "Kurz vorausschauen (0,25 s)": {"tiefe": 1},
    "Weit vorausdenken im Netz": {"voraus": 60},
    "Wahres Modell als Maß": {"modell": "wahr"},
}
PRESET_HELP = {
    "Nach 500 echten Schritten (Voreinstellung)": "Modell aus 500 echten Schritten, Start unten in Ruhe. Zufalls-Seed 2 erreicht 80 % nach 500 Schritten, so wie der Median der zehn Läufe.",
    "Nur 250 Zufallsschritte": "Das Modell hat nur die ersten 250 Schritte mit Zufallszügen gesehen.",
    "Nach 3000 Schritten": "Das Modell nach 3000 echten Schritten.",
    "Kurz vorausschauen (0,25 s)": "Experiment 2 mit Tiefe 5 Schritte: nur 3 Zugfolgen.",
    "Weit vorausdenken im Netz": "Experiment 1: 60 Schritte im Netz vorausrechnen.",
    "Wahres Modell als Maß": "Experiment 2 mit der wahren Bewegungsgleichung statt des Netzes.",
}
