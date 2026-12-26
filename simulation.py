"""Section 4.4 - Signal simulé, dont la fréquence exacte est connue."""
import numpy as np


def signal_simule(freq, duree=10.0, fs=25.0, bruit=0.3, harmonique=0.3, graine=0):
    """Fondamentale + harmonique 2 + dérive lente + bruit blanc gaussien.

    freq  : nombre (rythme constant) ou fonction t -> fréquence en Hz.
    bruit : écart-type du bruit (la fondamentale a une amplitude de 1).
    Renvoie (t, x, f_vraie), f_vraie étant la fréquence à chaque instant.
    """
    rng = np.random.default_rng(graine)
    t = np.arange(int(duree * fs)) / fs
    f = np.broadcast_to(freq(t) if callable(freq) else float(freq), t.shape)
    phase = 2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)
    x = np.sin(phase) + harmonique * np.sin(2 * phase + 0.5)
    x = x + 0.2 * t / duree + bruit * rng.standard_normal(len(t))
    return t, (x - x.mean()) / x.std(), f


def changement_rythme(f1=1.0, f2=2.0, instant=5.0):
    """Le rythme passe brusquement de f1 à f2 à l'instant donné."""
    return lambda t: np.where(t < instant, f1, f2)
