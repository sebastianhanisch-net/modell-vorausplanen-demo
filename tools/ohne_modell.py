"""PPO und SAC ohne Modell am Pendel (PyTorch, nur CPU). Gelernt wird in derselben Welt wie in der App (mvp_welt, Starts aus SplitMix64),
ausgewertet mit reinem numpy auf den 100 Teststarts der Messung; die Zufallszahlen beim Lernen kommen von PyTorch.

PPO nach Schulman u. a., SAC für diskrete Aktionen nach Christodoulou (beide Arbeiten hier nicht zitiert, nur als Verfahrensnamen benutzt).
Einstellungen aus der Vorarbeit (tools/abstimmung_vorarbeit.txt), dort auf anderen Zufalls-Seeds gewählt.

Aufruf:  python tools/ohne_modell.py ppo|sac SEED AUSGABE.json"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mvp_messung as M  # noqa: E402
import mvp_welt as W  # noqa: E402

torch.set_num_threads(1)

PPO = dict(n_umg=4, t=128, epochen=24, mb=128, lr=3e-3, gamma=0.95, lam=0.95, ent=0.0, rs=0.25, breite=128, abfall=300000,
           kurve=10240, maximum=60000)
SAC = dict(n_umg=1, utd=8, lr=1e-3, gamma=0.98, rs=0.25, ent=0.3, nstep=3, breite=128, batch=128, tau=0.01, vorlauf=500, kurve=3000,
           maximum=10000)


class NumpyPolitik:
    """Gierige Politik eines dreischichtigen Netzes in numpy (aktiv: tanh bei PPO, relu bei SAC)."""

    def __init__(self, netz: nn.Sequential, aktiv: str):
        self.g = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in netz if isinstance(m, nn.Linear)]
        self.f = np.tanh if aktiv == "tanh" else (lambda x: np.maximum(x, 0.0))

    def start(self, n):
        pass

    def ausgabe(self, obs):
        x = obs
        for w, b in self.g[:-1]:
            x = self.f(x @ w.T + b)
        w, b = self.g[-1]
        return x @ w.T + b

    def akt(self, obs):
        return self.ausgabe(obs).argmax(axis=1)


def pruefe_numpy(netz, aktiv):
    probe = torch.from_numpy(np.linspace(-1, 1, 30, dtype=np.float32).reshape(10, 3))
    with torch.no_grad():
        t = netz(probe).numpy()
    n = NumpyPolitik(netz, aktiv).ausgabe(probe.numpy())
    assert np.allclose(t, n, atol=1e-4), "numpy-Nachbau weicht ab"


def netz_tanh(ein, aus, b, klein=1.0):
    m = nn.Sequential(nn.Linear(ein, b), nn.Tanh(), nn.Linear(b, b), nn.Tanh(), nn.Linear(b, aus))
    with torch.no_grad():
        m[-1].weight *= klein
        m[-1].bias *= 0
    return m


def netz_relu(ein, aus, b):
    m = nn.Sequential(nn.Linear(ein, b), nn.ReLU(), nn.Linear(b, b), nn.ReLU(), nn.Linear(b, aus))
    with torch.no_grad():
        m[-1].weight *= 0.01
        m[-1].bias *= 0
    return m


class Verlauf:
    def __init__(self, cfg):
        self.punkte, self.naechste, self.erreicht, self.cfg = [], M.RUNDE, False, cfg

    def faellig(self, schritte):
        return schritte >= self.naechste

    def eintrag(self, schritte, politik):
        self.naechste = (schritte // M.RUNDE + 1) * M.RUNDE
        erfolg, r, _ = W.auswerten(politik)
        self.punkte.append({"schritte": int(schritte), "erfolg": erfolg, "belohnung": round(r, 2)})
        self.erreicht = self.erreicht or erfolg >= M.SCHWELLE

    def fertig(self, schritte):
        return (schritte >= self.cfg["kurve"] and self.erreicht) or schritte >= self.cfg["maximum"]


def lauf_ppo(seed, c=PPO):
    torch.manual_seed(seed)
    n, T = c["n_umg"], c["t"]
    welt = W.Pendel(n, seed)
    pi, v = netz_tanh(W.D_OBS, W.N_AKT, c["breite"], 0.01), netz_tanh(W.D_OBS, 1, c["breite"])
    par = list(pi.parameters()) + list(v.parameters())
    opt = torch.optim.Adam(par, c["lr"], fused=True)
    O = torch.zeros(T, n, W.D_OBS)
    A = torch.zeros(T, n, dtype=torch.long)
    LP, V, R, ENDE = (torch.zeros(T, n) for _ in range(4))
    log = Verlauf(c)
    obs = welt.beob()
    schritte, gamma = 0, c["gamma"]
    while True:
        for t in range(T):
            o = torch.from_numpy(obs)
            with torch.no_grad():
                logp = pi(o).log_softmax(1)
                a = torch.multinomial(logp.exp(), 1)[:, 0]
                V[t] = v(o)[:, 0]
            O[t], A[t], LP[t] = o, a, logp.gather(1, a[:, None])[:, 0]
            obs, r, ende, letzte = welt.schritt(a.numpy())
            r = torch.from_numpy(r * c["rs"])
            if ende.any():  # Zeitgrenze: mit dem Wert der letzten Beobachtung weiterrechnen
                with torch.no_grad():
                    m = torch.from_numpy(ende)
                    r[m] += gamma * v(torch.from_numpy(letzte))[m, 0]
            R[t] = r
            ENDE[t] = torch.from_numpy(ende.astype(np.float32))
        schritte += n * T
        with torch.no_grad():
            w = v(torch.from_numpy(obs))[:, 0]
            gae = torch.zeros(n)
            ADV = torch.zeros(T, n)
            for t in reversed(range(T)):
                weiter = 1 - ENDE[t]
                delta = R[t] + gamma * w * weiter - V[t]
                gae = delta + gamma * c["lam"] * weiter * gae
                ADV[t], w = gae, V[t]
        ziel = (ADV + V).reshape(-1)
        o, a, lp, adv = O.reshape(T * n, -1), A.reshape(-1), LP.reshape(-1), ADV.reshape(-1)
        lr_jetzt = c["lr"] * max(0.1, 1 - 0.9 * schritte / c["abfall"])
        for gr in opt.param_groups:
            gr["lr"] = lr_jetzt
        for _ in range(c["epochen"]):
            for idx in torch.randperm(T * n).split(c["mb"]):
                logp = pi(o[idx]).log_softmax(1)
                q = (logp.gather(1, a[idx, None])[:, 0] - lp[idx]).exp()
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
                verlust = (-torch.min(q * ad, q.clamp(0.8, 1.2) * ad).mean()
                           + 0.5 * (v(o[idx])[:, 0] - ziel[idx]).pow(2).mean()
                           + c["ent"] * (logp.exp() * logp).sum(1).mean())
                opt.zero_grad()
                verlust.backward()
                nn.utils.clip_grad_norm_(par, 0.5)
                opt.step()
        if log.faellig(schritte):
            log.eintrag(schritte, NumpyPolitik(pi, "tanh"))
            if log.fertig(schritte):
                break
    pruefe_numpy(pi, "tanh")
    return log.punkte


def lauf_sac(seed, c=SAC):
    torch.manual_seed(seed)
    n = c["n_umg"]
    welt = W.Pendel(n, seed)
    b = c["breite"]
    pi, q1, q2 = netz_relu(W.D_OBS, W.N_AKT, b), netz_relu(W.D_OBS, W.N_AKT, b), netz_relu(W.D_OBS, W.N_AKT, b)
    z1, z2 = netz_relu(W.D_OBS, W.N_AKT, b), netz_relu(W.D_OBS, W.N_AKT, b)
    z1.load_state_dict(q1.state_dict())
    z2.load_state_dict(q2.state_dict())
    log_alpha = torch.tensor(math.log(0.1), requires_grad=True)
    ziel_h = c["ent"] * math.log(W.N_AKT)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), c["lr"], fused=True)
    opt_pi = torch.optim.Adam(pi.parameters(), c["lr"], fused=True)
    opt_al = torch.optim.Adam([log_alpha], c["lr"], fused=True)
    cap = c["maximum"] // n + 2
    O = np.zeros((n, cap, W.D_OBS), np.float32)
    O2 = np.zeros((n, cap, W.D_OBS), np.float32)
    A = np.zeros((n, cap), np.int64)
    R = np.zeros((n, cap), np.float32)
    E = np.zeros((n, cap), bool)
    log = Verlauf(c)
    obs = welt.beob()
    gen = torch.Generator().manual_seed(seed + 100)
    schritte, t, schuld, gamma = 0, 0, 0.0, c["gamma"]
    while True:
        if schritte < c["vorlauf"]:
            a = torch.randint(0, W.N_AKT, (n,), generator=gen).numpy()
        else:
            with torch.no_grad():
                a = torch.multinomial(pi(torch.from_numpy(obs)).softmax(1), 1, generator=gen)[:, 0].numpy()
        neu_obs, r, ende, letzte = welt.schritt(a)
        O[:, t], A[:, t], R[:, t], O2[:, t], E[:, t] = obs, a, r * c["rs"], letzte, ende
        obs = neu_obs
        t += 1
        schritte += n
        if schritte >= c["vorlauf"]:
            schuld += n * c["utd"]
        while schuld >= 1:
            schuld -= 1
            i = torch.randint(0, n, (c["batch"],), generator=gen).numpy()
            j = torch.randint(0, t, (c["batch"],), generator=gen).numpy()
            ret = np.zeros(c["batch"], np.float32)
            disc = np.ones(c["batch"], np.float32)
            jj = j.copy()
            weiter = np.ones(c["batch"], bool)
            letzter = j.copy()
            for k in range(c["nstep"]):   # n-Schritt-Ziel, nicht über Episodenende oder Speicherende hinaus
                ret += np.where(weiter, disc * R[i, jj], 0)
                disc = np.where(weiter, disc * gamma, disc)
                letzter = np.where(weiter, jj, letzter)
                weiter &= ~E[i, jj] & (jj + 1 < t)
                jj = np.minimum(jj + 1, t - 1)
            o, o2 = torch.from_numpy(O[i, j]), torch.from_numpy(O2[i, letzter])
            ak = torch.from_numpy(A[i, j])[:, None]
            alpha = float(log_alpha.detach().exp())
            with torch.no_grad():
                lp2 = pi(o2).log_softmax(1)
                v2 = (lp2.exp() * (torch.min(z1(o2), z2(o2)) - alpha * lp2)).sum(1)
                ziel = torch.from_numpy(ret) + torch.from_numpy(disc) * v2
            qa1, qa2 = q1(o), q2(o)
            vq = ((qa1.gather(1, ak)[:, 0] - ziel) ** 2).mean() + ((qa2.gather(1, ak)[:, 0] - ziel) ** 2).mean()
            opt_q.zero_grad()
            vq.backward()
            opt_q.step()
            lp = pi(o).log_softmax(1)
            p = lp.exp()
            vpi = (p * (alpha * lp - torch.min(qa1, qa2).detach())).sum(1).mean()
            opt_pi.zero_grad()
            vpi.backward()
            opt_pi.step()
            h = -(p * lp).sum(1).mean().detach()
            val = log_alpha.exp() * (h - ziel_h)
            opt_al.zero_grad()
            val.backward()
            opt_al.step()
            with torch.no_grad():
                for zn, qn in ((z1, q1), (z2, q2)):
                    torch._foreach_lerp_(list(zn.parameters()), list(qn.parameters()), c["tau"])
        if log.faellig(schritte):
            log.eintrag(schritte, NumpyPolitik(pi, "relu"))
            if log.fertig(schritte):
                break
    pruefe_numpy(pi, "relu")
    return log.punkte


LAEUFE = {"ppo": lauf_ppo, "sac": lauf_sac}

if __name__ == "__main__":
    art, seed, ziel = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    t = time.time()
    punkte = LAEUFE[art](seed)
    ziel.write_text(json.dumps({"art": art, "seed": seed, "sekunden": round(time.time() - t, 1), "punkte": punkte}), encoding="utf-8")
    print(f"{art} Seed {seed}: erreicht {M.erreicht_bei(punkte)}, {time.time() - t:.0f} s", flush=True)
