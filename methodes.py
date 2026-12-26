"""Section 4.3 - Les trois méthodes : pics, FFT globale et STFT.

Chaque méthode renvoie "N" (nombre de répétitions) et "f" (cadence en Hz).
"""
import numpy as np
from scipy.signal import detrend, find_peaks, medfilt

F_MIN, F_MAX = 0.3, 5.0    # bande de recherche (Hz)
ALPHA = 0.5                # lissage exponentiel
PROMINENCE = 0.30          # fraction de l'amplitude du signal
ECART_MIN = 0.2            # écart minimal entre deux sommets (s)
FACTEUR_ZEROS = 8          # complété par des zéros jusqu'à 8 fois la longueur
FENETRE = 2.0              # fenêtre de Hann de la STFT (s)
DUREE_MEDIAN = 0.5         # filtre médian sur la cadence (s)


def lissage_exponentiel(x, alpha=ALPHA):
    """s[t] = alpha * x[t] + (1 - alpha) * s[t-1]"""
    s = np.empty(len(x))
    s[0] = x[0]
    for t in range(1, len(x)):
        s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]
    return s


def methode_pics(x, fs):
    s = lissage_exponentiel(detrend(x))
    pics, _ = find_peaks(s, prominence=PROMINENCE * np.ptp(s),
                         distance=max(1, int(round(ECART_MIN * fs))))
    # Cadence : même formule que la cadence de référence (section 4.1).
    f = ((len(pics) - 1) * fs / (pics[-1] - pics[0]) if len(pics) > 1
         else len(pics) * fs / len(x))
    return {"N": float(len(pics)), "f": f,
            "pics": pics, "lisse": s}


def _spectre(morceaux, fs):
    """|X[k]| de chaque morceau (dernier axe), avec Hann et zéros ajoutés."""
    L = morceaux.shape[-1]
    w = np.hanning(L)
    X = np.fft.rfft(morceaux * w, n=FACTEUR_ZEROS * L, axis=-1)
    return np.fft.rfftfreq(FACTEUR_ZEROS * L, 1 / fs), 2 * np.abs(X) / w.sum()


def _frequence_dominante(freqs, amp):
    bande = (freqs >= F_MIN) & (freqs <= F_MAX)
    return freqs[bande][np.argmax(amp[..., bande], axis=-1)]


def methode_fft(x, fs):
    freqs, amp = _spectre(detrend(x), fs)
    f = float(_frequence_dominante(freqs, amp))
    return {"N": f * len(x) / fs, "f": f, "freqs": freqs, "amp": amp}


def methode_stft(x, fs, fenetre=FENETRE):
    """Fenêtre glissant image par image, médiane, puis intégrale de f(t).

    Une fenêtre complète n'existe que de Tw/2 à D - Tw/2. Aux bords, la
    cadence de la première (ou dernière) fenêtre est prolongée, pour pouvoir
    intégrer de 0 à D.
    """
    x = detrend(x)
    L = min(len(x), int(round(fenetre * fs)))
    morceaux = np.lib.stride_tricks.sliding_window_view(x, L)
    freqs, S = _spectre(morceaux, fs)
    f_t = _frequence_dominante(freqs, S)
    avant = (L - 1) // 2
    f_t = np.pad(f_t, (avant, len(x) - len(f_t) - avant), mode="edge")
    k = 2 * (int(round(DUREE_MEDIAN * fs)) // 2) + 1            # impair
    f_t = medfilt(np.pad(f_t, k // 2, mode="edge"), k)[k // 2:-(k // 2)]
    N = f_t.sum() / fs                                          # intégrale
    return {"N": N, "f": N * fs / len(x), "f_t": f_t,
            "t": np.arange(len(x)) / fs, "freqs": freqs, "S": S.T,
            "t_fenetres": (np.arange(len(S)) + (L - 1) / 2) / fs,
            "fenetre": L / fs}


def estimer_tout(x, fs):
    return {"Pics": methode_pics(x, fs), "FFT": methode_fft(x, fs),
            "STFT": methode_stft(x, fs)}
