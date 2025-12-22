import cv2
import numpy as np

def optical_flow_stats(video_path, max_frames=150):
    cap = cv2.VideoCapture(video_path)
    ret, prev = cap.read()
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    divergences = []

    count = 0
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        div = np.mean(np.abs(np.gradient(flow[..., 0])[0] +
                              np.gradient(flow[..., 1])[1]))
        divergences.append(div)

        prev_gray = gray
        count += 1

    cap.release()
    return [np.mean(divergences), np.std(divergences)]
