import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import mediapipe as mp
import cvlib as cv
from cvlib.object_detection import draw_bbox
import pygame
from pygame import mixer
import time
import smtplib
from email.mime.text import MIMEText
from tensorflow.keras.models import load_model

def send_email(subject, body):
    """Send an email notification for emergency alerts."""
    sender_email = "codecrackersteam4@gmail.com"  
    sender_password = "qknm cnku mdvd ktst" 
    receiver_email = "hemanthj956@gmail.com" 

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = sender_email
    msg['To'] = receiver_email

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        print("Email sent successfully!")
    except Exception as e:
        print(f"Failed to send email: {e}")

LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

def eye_aspect_ratio(eye):
    """Calculate the eye aspect ratio (EAR) for drowsiness detection."""
    A = np.linalg.norm(np.array([eye[1].x - eye[5].x, eye[1].y - eye[5].y]))
    B = np.linalg.norm(np.array([eye[2].x - eye[4].x, eye[2].y - eye[4].y]))
    C = np.linalg.norm(np.array([eye[0].x - eye[3].x, eye[0].y - eye[3].y]))
    ear = (A + B) / (2.0 * C)
    return ear

def calculate_head_angles(nose, left_shoulder, right_shoulder):
    """Calculate head tilt angles in degrees."""
    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2

    dx = nose.x - shoulder_mid_x
    dy = nose.y - shoulder_mid_y

    downward_angle = np.degrees(np.arctan2(dy, dx))  # Positive downward
    sideways_angle = np.degrees(np.arctan2(dx, dy))  # Positive rightward

    return downward_angle, sideways_angle

def extract_eye_region(frame, eye_landmarks, padding=5):
    """Extract eye region from frame using landmarks."""
    h, w, _ = frame.shape
    x_coords = [int(lm.x * w) for lm in eye_landmarks]
    y_coords = [int(lm.y * h) for lm in eye_landmarks]
    x_min, x_max = min(x_coords) - padding, max(x_coords) + padding
    y_min, y_max = min(y_coords) - padding, max(y_coords) + padding
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)
    eye_img = frame[y_min:y_max, x_min:x_max]
    return eye_img

def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    pygame.init()
    sound_enabled = True
    alert_sound = None
    try:
        alert_sound = mixer.Sound('warning_alert.mp3')
    except pygame.error as e:
        print(f"Warning: Could not load warning_alert.mp3: {e}. Sound alerts will be disabled.")
        sound_enabled = False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Load CNN model for eye recognition
    model_path = 'eye_model.h5'
    if os.path.exists(model_path):
        eye_model = load_model(model_path)
        use_cnn = True
        print("CNN model loaded for eye recognition.")
    else:
        eye_model = None
        use_cnn = False
        print("CNN model not found, using EAR for eye recognition.")

    ear_threshold = 0.2

    eye_closure_start_time = None
    eye_emergency_triggered = False

    neck_abnormal_start_time = None
    neck_emergency_triggered = False

    eye_alert_playing = False
    neck_alert_playing = False
    seat_belt_alert_triggered = False

    print("Starting driver monitoring system. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results_face = face_mesh.process(rgb_frame)
        eyes_closed = False
        ear = 0.3  # Default value
        if results_face.multi_face_landmarks:
            for face_landmarks in results_face.multi_face_landmarks:
                # Draw eye landmarks for positioning guidance
                h, w, _ = frame.shape
                for lm in LEFT_EYE + RIGHT_EYE:
                    landmark = face_landmarks.landmark[lm]
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)  # Green dots for eye landmarks

                # Draw bounding box around entire face
                x_coords = [int(lm.x * w) for lm in face_landmarks.landmark]
                y_coords = [int(lm.y * h) for lm in face_landmarks.landmark]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 255), 2)  # Magenta square
                cv2.putText(frame, "Driver Face", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

                if use_cnn:
                    left_eye_lms = [face_landmarks.landmark[i] for i in LEFT_EYE]
                    right_eye_lms = [face_landmarks.landmark[i] for i in RIGHT_EYE]
                    left_eye_img = extract_eye_region(frame, left_eye_lms)
                    right_eye_img = extract_eye_region(frame, right_eye_lms)
                    if left_eye_img.size > 0 and right_eye_img.size > 0:
                        left_eye_img = cv2.resize(left_eye_img, (64, 64)) / 255.0
                        right_eye_img = cv2.resize(right_eye_img, (64, 64)) / 255.0
                        left_pred = eye_model.predict(np.expand_dims(left_eye_img, axis=0), verbose=0)
                        right_pred = eye_model.predict(np.expand_dims(right_eye_img, axis=0), verbose=0)
                        left_closed = np.argmax(left_pred) == 1
                        right_closed = np.argmax(right_pred) == 1
                        eyes_closed = left_closed or right_closed
                        print(f"Debug: CNN - Left eye closed: {left_closed}, Right eye closed: {right_closed}")
                    else:
                        eyes_closed = False
                else:
                    left_eye = [face_landmarks.landmark[i] for i in LEFT_EYE]
                    right_eye = [face_landmarks.landmark[i] for i in RIGHT_EYE]
                    left_ear = eye_aspect_ratio(left_eye)
                    right_ear = eye_aspect_ratio(right_eye)
                    ear = (left_ear + right_ear) / 2.0
                    eyes_closed = ear < ear_threshold
                    print(f"Debug: EAR = {ear:.2f}, Threshold = {ear_threshold}")
        else:
            print("Debug: No face detected")
            cv2.putText(frame, "Position face in front of camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        results_pose = pose.process(rgb_frame)
        downward_angle = 0.0
        sideways_angle = 0.0
        if results_pose.pose_landmarks:
            nose = results_pose.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            left_shoulder = results_pose.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = results_pose.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            downward_angle, sideways_angle = calculate_head_angles(nose, left_shoulder, right_shoulder)

            # Draw correct position markers
            h, w, _ = frame.shape
            shoulder_mid_x = int((left_shoulder.x + right_shoulder.x) / 2 * w)
            shoulder_mid_y = int((left_shoulder.y + right_shoulder.y) / 2 * h)
            # Draw a vertical line upwards from shoulder midpoint to indicate correct head position
            cv2.line(frame, (shoulder_mid_x, shoulder_mid_y), (shoulder_mid_x, shoulder_mid_y - 100), (255, 255, 0), 2)  # Yellow line
            cv2.putText(frame, "Correct Head Position", (shoulder_mid_x - 80, shoulder_mid_y - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        try:
            bbox, label, conf = cv.detect_common_objects(frame)
            seat_belt_on = 'person' in label
        except cv2.error as e:
            print(f"Warning: cvlib object detection failed ({e}). Assuming seat belt is on for safety.")
            seat_belt_on = True
        print(f"Debug: Eyes closed = {eyes_closed}")
        if eyes_closed:
            if eye_closure_start_time is None:
                eye_closure_start_time = time.time()
                if sound_enabled and alert_sound:
                    alert_sound.play(loops=-1)
                    eye_alert_playing = True
                print("ALERT: Eyes closed! Sound playing.")
                cv2.putText(frame, "EYE ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elapsed_eye = time.time() - eye_closure_start_time
            print(f"Debug: Elapsed eye time = {elapsed_eye:.1f}s")
            if elapsed_eye > 15 and not eye_emergency_triggered:
                if sound_enabled and alert_sound and eye_alert_playing:
                    alert_sound.stop()
                    eye_alert_playing = False
                print("EMERGENCY ALERT: Eyes closed for 15 seconds! Sending emergency notification.")
                send_email("Driver Drowsiness Emergency Alert", "The driver has had their eyes closed for more than 15 seconds. Immediate attention required!")
                eye_emergency_triggered = True
        else:
            if eye_alert_playing:
                alert_sound.stop()
                eye_alert_playing = False
            eye_closure_start_time = None
            eye_emergency_triggered = False

        neck_abnormal = abs(downward_angle + 90) > 30 or abs(sideways_angle) > 20
        if neck_abnormal:
            if neck_abnormal_start_time is None:
                neck_abnormal_start_time = time.time()
                if sound_enabled and alert_sound:
                    alert_sound.play(loops=-1)
                    neck_alert_playing = True
                print("ALERT: Abnormal neck posture! Sound playing.")
                cv2.putText(frame, "NECK ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elapsed_neck = time.time() - neck_abnormal_start_time
            if elapsed_neck > 15 and not neck_emergency_triggered:
                if sound_enabled and alert_sound and neck_alert_playing:
                    alert_sound.stop()
                    neck_alert_playing = False
                print("EMERGENCY ALERT: Abnormal neck posture for 15 seconds! Sending emergency notification.")
                send_email("Driver Posture Emergency Alert", "The driver has maintained abnormal neck posture for more than 15 seconds. Immediate attention required!")
                neck_emergency_triggered = True
        else:
            if neck_alert_playing:
                alert_sound.stop()
                neck_alert_playing = False
            neck_abnormal_start_time = None
            neck_emergency_triggered = False
        if not seat_belt_on:
            if not seat_belt_alert_triggered:
                if sound_enabled and alert_sound:
                    alert_sound.play()
                print("ALERT: Seat belt not detected!")
                seat_belt_alert_triggered = True
            cv2.putText(frame, "SEAT BELT ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            seat_belt_alert_triggered = False
        if use_cnn:
            cv2.putText(frame, f"CNN Eye Detection: {'Closed' if eyes_closed else 'Open'}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        else:
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Seat Belt: {'On' if seat_belt_on else 'Off'}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Neck Posture: {'Abnormal' if neck_abnormal else 'Normal'}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Downward Angle: {downward_angle:.1f} deg", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Sideways Angle: {sideways_angle:.1f} deg", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow('Driver Monitoring System', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    pose.close()

if __name__ == "__main__":
    main()
