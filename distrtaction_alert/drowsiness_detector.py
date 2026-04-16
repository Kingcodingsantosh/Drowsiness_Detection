import cv2
import mediapipe as mp
import numpy as np
import time

# EAR (Eye Aspect Ratio) formula: 
# $$EAR = \frac{||p2 - p6|| + ||p3 - p5||}{2 ||p1 - p4||}$$
def eye_aspect_ratio(landmarks, eye_indices):
    pts = [landmarks[i] for i in eye_indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(landmarks, mouth_indices):
    pts = [landmarks[i] for i in mouth_indices]
    A = np.linalg.norm(pts[2] - pts[6]) # Top to bottom
    B = np.linalg.norm(pts[3] - pts[7]) # Top to bottom
    C = np.linalg.norm(pts[0] - pts[4]) # Left to right
    return (A + B) / (2.0 * C)

def classify_state(ear, mar, yaw_ratio):
    # Thresholds may need tuning based on your camera distance
    if ear < 0.21: 
        return "Drowsy"
    elif mar > 0.50:
        return "Yawning"
    elif yaw_ratio < 0.5 or yaw_ratio > 1.8:
        return "Distracted"
    else:
        return "Focused"

cap = cv2.VideoCapture(0)
alert_time = 0

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat

# Use context manager for better resource handling
BaseOptions = python.BaseOptions(model_asset_path='models/face_landmarker.task')
FaceLandmarkerOptions = vision.FaceLandmarkerOptions(
    base_options=BaseOptions,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
with vision.FaceLandmarker.create_from_options(FaceLandmarkerOptions) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: 
            break
        
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int(time.time() * 1000)
        mp_image_frame = Image(image_format=ImageFormat.SRGB, data=rgb)
        results = landmarker.detect_for_video(mp_image_frame, timestamp_ms)
        
        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            coords = np.array([[lm.x * w, lm.y * h] for lm in landmarks])

            # Eye and Mouth indices (FaceLandmarker has 478 points matching FaceMesh + iris)
            left_eye_ids = [33, 160, 158, 133, 153, 144]
            mouth_ids = [78, 81, 82, 13, 311, 308, 312, 14]
            
            ear = eye_aspect_ratio(coords, left_eye_ids)
            mar = mouth_aspect_ratio(coords, mouth_ids)

            # Improved Yaw Estimation: Compare nose distance to face edges
            # 1: Nose tip, 234: Left edge, 454: Right edge
            left_dist = np.linalg.norm(coords[1] - coords[234])
            right_dist = np.linalg.norm(coords[1] - coords[454])
            yaw_ratio = left_dist / (right_dist + 1e-6)

            state = classify_state(ear, mar, yaw_ratio)

            # Visual Feedback
            color = (0, 255, 0) if state == "Focused" else (0, 0, 255)
            cv2.putText(frame, f"STATE: {state}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Simplified Alert Logic
            if state != "Focused":
                if time.time() - alert_time > 3: # 3-second buffer
                    print(f"ALARM: User is {state}!")
                    # playsound("alert.mp3") 
                    alert_time = time.time()

        cv2.imshow('FocusGuard AI', frame)
        if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()

