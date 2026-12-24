"""Permalink (Begrenzen und Einrasten auf die Reglerstufen), Presets und Schnellstart (Standardmuster aus dem Demo-Portfolio)."""

import math
from dataclasses import dataclass

import streamlit as st

import mvp_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    optionen: tuple

    @property
    def lo(self):
        return self.optionen[0]

    @property
    def hi(self):
        return self.optionen[-1]


SETTING_SPECS = {
    "stand_wahl": SettingSpec("stand", int, C.DEFAULT_STAND, C.STAENDE),
    "seed_wahl": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEEDS),
    "start_wahl": SettingSpec("start", str, C.DEFAULT_START, C.STARTLAGEN),
    "voraus_wahl": SettingSpec("voraus", int, C.DEFAULT_VORAUS, C.VORAUS),
    "tiefe_wahl": SettingSpec("tiefe", int, C.DEFAULT_TIEFE, C.TIEFEN),
    "modell_wahl": SettingSpec("modell", str, C.DEFAULT_MODELL, C.MODELLE),
}
PRESET_KEYS = {"stand": "stand_wahl", "seed": "seed_wahl", "start": "start_wahl", "voraus": "voraus_wahl", "tiefe": "tiefe_wahl",
               "modell": "modell_wahl"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if spec.caster is str:
        return wert if wert in spec.optionen else None
    if spec.caster is float and not math.isfinite(wert):
        return None
    return min(spec.optionen, key=lambda o: abs(o - wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
               for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")
