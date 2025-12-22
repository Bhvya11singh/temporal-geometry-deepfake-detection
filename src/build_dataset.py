import os
import sys
import numpy as np
from tqdm import tqdm

# Ensure src/ is on Python path (important for VS Code)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from extract_landmarks import extract_landmarks
from temporal_features import temporal_rank_features, temporal_smoothness
from geometric_features import geometric_ratios
from optical_flow_features import optical_flow_stats


# Facial landmark index pairs (MediaPipe)
PAIRS = [(33, 263), (1, 13), (61, 291)]


def process_video(video_path):
    """
    Extracts all features for a single video.
    """
    X = extract_landmarks(video_path)

    if X is None or len(X) < 10:
        raise ValueError("Insufficient landmark data")

    features = []
    features.extend(temporal_rank_features(X))
    features.extend(temporal_smoothness(X))
    features.extend(geometric_ratios(X, PAIRS))
    features.extend(optical_flow_stats(video_path))

    return features


def build(data_dir):
    """
    Builds feature matrix X and label vector y.
    Expects:
        data/
          ├── real/
          └── fake/
    """
    X, y = [], []

    classes = ["real", "fake"]

    for label, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)

        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing folder: {folder}")

        for vid in tqdm(os.listdir(folder), desc=f"Processing {cls} videos"):
            video_path = os.path.join(folder, vid)

            try:
                feats = process_video(video_path)
                X.append(feats)
                y.append(label)
            except Exception as e:
                print(f"[WARNING] Skipping {vid}: {e}")
                continue

    return np.asarray(X), np.asarray(y)
