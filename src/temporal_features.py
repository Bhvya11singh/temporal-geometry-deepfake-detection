import numpy as np
from scipy.fft import fft

def temporal_rank_features(X):
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    energy = S / np.sum(S)
    entropy = -np.sum(energy * np.log(energy + 1e-8))

    rank_90 = np.sum(np.cumsum(energy) < 0.9)

    return [
        np.sum(S),          # nuclear norm
        entropy,
        rank_90
    ]

def temporal_smoothness(X):
    d1 = np.diff(X, axis=0)
    d2 = np.diff(d1, axis=0)

    jerk = np.mean(np.linalg.norm(d2, axis=1))

    freq = np.abs(fft(d1, axis=0))
    high_freq_energy = np.mean(freq[int(0.6 * len(freq)):])

    return [jerk, high_freq_energy]
