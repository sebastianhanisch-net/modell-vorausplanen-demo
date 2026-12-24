"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import mvp_constants as C
import mvp_welt as W


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360, unten=-0.25):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=unten),
                      plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _stab(theta):
    """Endpunkt des Pendels: theta = 0 zeigt nach oben."""
    return float(np.sin(theta)), float(np.cos(theta))


def figur_pendel(theta, aktion, je: int = C.BILDER_JE, dt: float = W.DT):
    """Film des Pendels (im Browser abspielbar). Das Drehmoment steht als Zeichen am Lager: links, keins, rechts."""
    zeichen = {0: "◀ dreht links herum", 1: "kein Drehmoment", 2: "dreht rechts herum ▶"}
    stellen = list(range(0, len(theta), je))
    if stellen[-1] != len(theta) - 1:
        stellen.append(len(theta) - 1)

    def spuren(i):
        x, y = _stab(theta[i])
        a = aktion[min(i, len(aktion) - 1)]
        return [go.Scatter(x=[0, x], y=[0, y], mode="lines", line=dict(color=C.COLOR_WAHR, width=6), hoverinfo="skip", showlegend=False),
                go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=26, color=C.COLOR_PLANER), hoverinfo="skip", showlegend=False),
                go.Scatter(x=[0], y=[-1.35], mode="text", text=[f"Zeit {i * dt:.1f} s · {zeichen[int(a)]}".replace(".", ",", 1)],
                           hoverinfo="skip", showlegend=False)]

    fig = go.Figure(data=spuren(0))
    fig.frames = [go.Frame(data=spuren(i), name=str(i)) for i in stellen]
    fig.add_shape(type="circle", x0=-1, x1=1, y0=-1, y1=1, line=dict(color="rgba(130,130,130,0.45)", dash="dot"))
    fig.add_shape(type="line", x0=0, x1=0, y0=1, y1=1.18, line=dict(color=C.COLOR_PLANER, width=3))
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0.0, y=1.12, xanchor="left",
                          buttons=[dict(label="▶ Abspielen", method="animate",
                                        args=[None, dict(frame=dict(duration=int(1000 * dt * je), redraw=False), fromcurrent=False,
                                                         transition=dict(duration=0))]),
                                   dict(label="⏸ Anhalten", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    fig.update_xaxes(range=[-1.5, 1.5], visible=False)
    fig.update_yaxes(range=[-1.55, 1.35], visible=False, scaleanchor="x")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _winkel_linie(theta, dt=W.DT):
    """Winkelverlauf auf [-pi, pi); an Sprüngen über ±pi wird die Linie unterbrochen."""
    w = W.winkel(np.asarray(theta, float))
    x = np.arange(len(w)) * dt
    ys, xs = [w[0]], [x[0]]
    for i in range(1, len(w)):
        if abs(w[i] - w[i - 1]) > np.pi:
            ys.append(None)
            xs.append((x[i] + x[i - 1]) / 2)
        ys.append(w[i])
        xs.append(x[i])
    return xs, ys


def _winkelachse(fig, **kw):
    fig.update_yaxes(title_text="Winkel (rad, 0 = oben)", range=[-3.35, 3.35], tickvals=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                     ticktext=["−π", "−π/2", "0", "π/2", "π"], **kw)


def figur_winkel(theta):
    """Winkel über die Zeit mit dem Erfolgsband (|Winkel| < 0,3 in den Schritten 151 bis 200)."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=W.ERFOLG_AB * W.DT, x1=W.T_EP * W.DT, y0=-W.ERFOLG_WINKEL, y1=W.ERFOLG_WINKEL,
                  fillcolor=C.COLOR_BAND, line_width=0, layer="below")
    x, y = _winkel_linie(theta)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=C.COLOR_PLANER, width=2.5), name="Winkel"))
    _winkelachse(fig)
    fig.update_xaxes(title_text="Zeit (s)")
    fig.add_annotation(x=(W.ERFOLG_AB + W.T_EP) / 2 * W.DT, y=0.75, text="Erfolgsfenster", showarrow=False,
                       font=dict(color=C.COLOR_PLANER))
    return _base(fig, 300)


def figur_vorhersage(wahr, gedacht):
    """Wahre Winkelbahn gegen die allein im Modell gerechnete (dieselben Züge)."""
    fig = go.Figure()
    for theta, farbe, name, strich in ((wahr, C.COLOR_WAHR, "wahre Welt", "solid"), (gedacht, C.COLOR_GEDACHT, "nur im Netz gerechnet", "dash")):
        x, y = _winkel_linie(theta)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=farbe, width=2.5, dash=strich), name=name))
    fig.add_vline(x=20 * W.DT, line=dict(color="gray", dash="dot", width=1))
    fig.add_annotation(x=20 * W.DT, y=3.1, text="Ende der Planung (20 Schritte)", showarrow=False, xanchor="left", font=dict(size=11))
    _winkelachse(fig)
    fig.update_xaxes(title_text="Zeit voraus (s)", range=[0, max(len(wahr) - 1, 20) * W.DT + 0.05])
    return _base(fig, 320)


def figur_folgen(bahnen, beste):
    """Alle probierten Folgen (Winkelverlauf), die beste hervorgehoben."""
    fig = go.Figure()
    x, y = [], []
    for i, b in enumerate(bahnen):
        if i == beste:
            continue
        xs, ys = _winkel_linie(b)
        x += xs + [None]
        y += ys + [None]
    fig.add_trace(go.Scatter(x=x, y=[None if v is None else round(float(v), 3) for v in y], mode="lines",
                             line=dict(color=C.COLOR_FOLGEN, width=1), name="alle anderen Folgen", hoverinfo="skip"))
    xs, ys = _winkel_linie(bahnen[beste])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_PLANER, width=3.5), name="beste Folge"))
    _winkelachse(fig)
    fig.update_xaxes(title_text="Zeit voraus (s)")
    return _base(fig, 320)


def figur_horizont(kurven: dict, schwelle: float):
    """kurven {stand: Medianfehler je Schritt}."""
    fig = go.Figure()
    for stand, f in kurven.items():
        fig.add_trace(go.Scatter(x=list(range(len(f))), y=[max(float(v), 1e-3) for v in f], mode="lines",
                                 line=dict(color=C.FARBEN_STAENDE[stand], width=2), name=f"{stand}"))
    fig.add_hline(y=schwelle, line=dict(color="gray", dash="dot"))
    fig.update_xaxes(title_text="Schritte voraus")
    fig.update_yaxes(title_text="Winkelfehler (rad, Median)", type="log", tickvals=[0.001, 0.01, 0.03, 0.1, 0.3, 1, 3])
    fig.update_layout(legend_title_text="echte Schritte")
    return _base(fig, 400)


def figur_tiefe(tiefen, mittel: dict, spannen: dict, namen: dict, ylabel: str, gewaehlt: tuple):
    """mittel {modell: [Wert je Tiefe]}, spannen {modell: (min, max) je Tiefe}; gewaehlt = (modell, Tiefe in Schritten)."""
    farben = {"wahr": C.COLOR_WAHR, "gelernt500": C.COLOR_GEDACHT, "gelernt3000": C.COLOR_PLANER}
    fig = go.Figure()
    for modell, werte in mittel.items():
        unten, oben = spannen[modell]
        fig.add_trace(go.Scatter(x=tiefen, y=werte, mode="lines+markers", line=dict(color=farben[modell], width=2),
                                 error_y=dict(type="data", symmetric=False, array=[o - w for o, w in zip(oben, werte)],
                                              arrayminus=[w - u for u, w in zip(unten, werte)], color=farben[modell], thickness=1),
                                 name=namen[modell]))
    modell, t = gewaehlt
    fig.add_trace(go.Scatter(x=[t], y=[mittel[modell][tiefen.index(t)]], mode="markers",
                             marker=dict(size=18, symbol="circle-open", color="black", line=dict(width=2)), name="gewählt"))
    fig.update_xaxes(title_text="Schritte voraus", tickvals=tiefen)
    fig.update_yaxes(title_text=ylabel)
    return _base(fig, 340, -0.3)


def figur_lernkurven(kurven: dict, einzeln: dict, x_max: int):
    """kurven {art: (x, median, min, max)}; einzeln {art: (x, werte)} für den gewählten Zufalls-Seed."""
    farben = {"planer": C.COLOR_PLANER, "sac": C.COLOR_SAC, "ppo": C.COLOR_PPO}
    namen = {"planer": "Planer mit gelerntem Modell", "sac": "SAC (ohne Modell)", "ppo": "PPO (ohne Modell)"}
    fig = go.Figure()
    for art, (x, med, lo, hi) in kurven.items():
        fig.add_trace(go.Scatter(x=list(x), y=list(med), mode="lines", line=dict(color=farben[art], width=3), name=f"{namen[art]}, Median"))
    for art, (x, w) in einzeln.items():
        fig.add_trace(go.Scatter(x=list(x), y=list(w), mode="lines+markers", line=dict(color=farben[art], width=1, dash="dot"),
                                 marker=dict(size=5), name=f"{namen[art]}, gewählter Seed"))
    fig.add_hline(y=0.8, line=dict(color="gray", dash="dash"))
    fig.update_xaxes(title_text="echte Schritte (Logarithmus)", type="log", range=[np.log10(230), np.log10(x_max * 1.05)],
                     tickvals=[250, 500, 1000, 2000, 3000, 5000, 10000, 20000], ticktext=["250", "500", "1.000", "2.000", "3.000", "5.000", "10.000", "20.000"])
    fig.update_yaxes(title_text="Erfolgsquote", range=[-0.03, 1.05])
    return _base(fig, 420, -0.3)
