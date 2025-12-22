import os
import numpy as np
from extract_landmarks import extract_landmarks
from temporal_features import temporal_rank_features, temporal_smoothness
from geometric_features import geometric_ratios
from optical_flow_features import optical_flow_stats
from tqdm import tqdm

pairs = [(33,263),(1,13),(61,291)]

def process_video(path):
    X = extract_landmarks(path)
    feats = []
    feats += temporal_rank_features(X)
    feats += temporal_smoothness(X)
    feats += geometric_ratios(X, pairs)
    feats += optical_flow_stats(path)
    return feats

def build(data_dir):
    X, y = [], []

    for label, cls in enumerate(["real", "fake"]):
        folder = os.path.join(data_dir, cls)
        for vid in tqdm(os.listdir(folder)):
            path = os.path.join(folder, vid)
            try:
                X.append(process_video(path))
                y.append(label)
            except:
                continue

    return np.array(X), np.array(y)
