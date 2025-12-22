import numpy as np

def geometric_ratios(X, idx_pairs):
    ratios = []

    for t in range(X.shape[0]):
        frame = X[t].reshape(-1, 2)
        dists = []
        for (i, j) in idx_pairs:
            d = np.linalg.norm(frame[i] - frame[j])
            dists.append(d)
        ratios.append(dists)

    ratios = np.array(ratios)
    return np.std(ratios, axis=0).tolist()
