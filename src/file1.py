from src.extract_landmarks import extract_landmarks
from src.temporal_features import temporal_rank_features, temporal_smoothness
from src.geometric_features import geometric_ratios
from src.optical_flow_features import optical_flow_stats

video = "data/test_real.mp4"

X = extract_landmarks(video)
print("Landmarks shape:", X.shape)

print("Temporal rank:", temporal_rank_features(X))
print("Temporal smoothness:", temporal_smoothness(X))

pairs = [(33,263),(1,13),(61,291)]
print("Geometric ratios:", geometric_ratios(X, pairs))

print("Optical flow:", optical_flow_stats(video))
