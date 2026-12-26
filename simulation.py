"""Section 4.4 - Signal simulé de cadence connue.

x[n] = -cos(phi[n]) + d[n] + b[n]
"""
import numpy as np

FS, DUREE, DERIVE = 30.0, 10.0, 0.5

CAS = {"A": ("rythme constant, 2 Hz", lambda t: np.full(len(t), 2.0)),
       "B": ("3 Hz puis 2 Hz après 4 s", lambda t: np.where(t < 4, 3.0, 2.0)),
       "C": ("rythme lent, 0,4 Hz", lambda t: np.full(len(t), 0.4))}


def signal_simule(cas, sigma, graine=0):
    """Renvoie (x, f, N) : signal, cadence vraie f[n] et vrai nombre N."""
    t = np.arange(int(DUREE * FS)) / FS
    f = CAS[cas][1](t)
    phi = 2 * np.pi / FS * np.concatenate(([0], np.cumsum(f)[:-1]))
    d = np.linspace(0, DERIVE, len(t))
    b = sigma * np.random.default_rng(graine).standard_normal(len(t))
    return -np.cos(phi) + d + b, f, f.sum() / FS
