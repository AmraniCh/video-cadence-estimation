"""Section 4.3 - Les trois méthodes : pics, FFT globale et STFT.

Chaque méthode reçoit un signal x[n] et sa fréquence d'échantillonnage fs, et
renvoie un dictionnaire dont la clé "f" est la cadence estimée en Hz.
"""
import numpy as np
from scipy.signal import find_peaks

F_MIN, F_MAX = 0.25, 5.0   # bande de recherche des mouvements humains (Hz)
ALPHA = 0.4                # paramètre du lissage exponentiel
PROMINENCE = 0.25          # relief minimal d'un pic (fraction de l'amplitude)
N_FFT = 4096               # zero-padding : grille de fréquences plus fine
NB_PERIODES = 3            # longueur de la fenêtre STFT, en périodes
PAS_STFT = 0.1             # pas de glissement R, en secondes


# ---------------------------------------------------------------- 1. Pics
def lissage_exponentiel(x, alpha=ALPHA):
    """s[t] = alpha * x[t] + (1 - alpha) * s[t-1]   (section 3.4)"""
    s = np.empty(len(x))
    s[0] = x[0]
    for t in range(1, len(x)):
        s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]
    return s


def methode_pics(x, fs, alpha=ALPHA):
    """Cadence = (nb de pics - 1) / (temps entre le premier et le dernier)."""
    s = lissage_exponentiel(x, alpha)
    amplitude = np.percentile(s, 95) - np.percentile(s, 5)
    pics, _ = find_peaks(s, prominence=PROMINENCE * amplitude,
                         distance=max(1, int(fs / F_MAX)))
    f = np.nan
    if len(pics) >= 2:
        f = (len(pics) - 1) * fs / (pics[-1] - pics[0])
    return {"f": f, "pics": pics, "lisse": s}


# ---------------------------------------------------------- 2. FFT globale
def _amplitude_fft(morceau, fs):
    """|X[k]| du morceau pondéré par une fenêtre de Hann."""
    n_fft = max(N_FFT, len(morceau))
    w = np.hanning(len(morceau))
    X = np.fft.rfft((morceau - morceau.mean()) * w, n=n_fft)
    return np.fft.rfftfreq(n_fft, 1 / fs), 2 * np.abs(X) / w.sum()


def methode_fft(x, fs):
    """Cadence = fréquence du maximum de |X[k]| dans la bande utile."""
    freqs, amp = _amplitude_fft(x, fs)
    bande = (freqs >= F_MIN) & (freqs <= F_MAX)
    f = freqs[bande][np.argmax(amp[bande])]
    return {"f": f, "freqs": freqs, "amp": amp}


# ----------------------------------------------------------------- 3. STFT
def fenetre_auto(x, fs, nb_periodes=NB_PERIODES):
    """Durée Tw = nb_periodes / f_FFT, bornée entre 1 s et 2/3 du signal.

    Une durée fixe ne convient pas à tous les mouvements : 2 s contiennent
    environ 5 sauts à la corde mais même pas un squat complet.
    """
    duree_max = max(1.0, 2 / 3 * len(x) / fs)   # la fenêtre doit pouvoir glisser
    return float(np.clip(nb_periodes / methode_fft(x, fs)["f"], 1.0, duree_max))


def methode_stft(x, fs, duree_fenetre=None):
    """Une FFT par fenêtre glissante, puis fréquence dominante de chacune.

    "f" est la moyenne des cadences locales ; "f_t" est la cadence locale.
    """
    if duree_fenetre is None:
        duree_fenetre = fenetre_auto(x, fs)
    L = min(len(x), int(round(duree_fenetre * fs)))
    R = max(1, int(round(PAS_STFT * fs)))
    debuts = np.arange(0, len(x) - L + 1, R)
    colonnes = []
    for d in debuts:
        freqs, amp = _amplitude_fft(x[d:d + L], fs)
        colonnes.append(amp)
    S = np.array(colonnes).T                          # (fréquence, temps)
    bande = (freqs >= F_MIN) & (freqs <= F_MAX)
    f_t = freqs[bande][np.argmax(S[bande], axis=0)]
    return {"f": f_t.mean(), "f_t": f_t, "t": (debuts + (L - 1) / 2) / fs,
            "freqs": freqs, "S": S, "duree_fenetre": L / fs}


def estimer_tout(x, fs):
    return {"Pics": methode_pics(x, fs), "FFT": methode_fft(x, fs),
            "STFT": methode_stft(x, fs)}
