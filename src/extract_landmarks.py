import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh

def extract_landmarks(video_path, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    landmarks_all = []

    with mp_face.FaceMesh(static_image_mode=False) as face_mesh:
        count = 0
        while cap.isOpened() and count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if result.multi_face_landmarks:
                face = result.multi_face_landmarks[0]
                lm = np.array([[p.x, p.y] for p in face.landmark])
                landmarks_all.append(lm.flatten())
                count += 1

    cap.release()
    return np.array(landmarks_all)
