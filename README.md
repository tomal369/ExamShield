# Exam Cheating Detection System-Examshield

## Project Overview

This project is an AI-based exam monitoring system developed for a Capstone Design project. The system uses a webcam to detect suspicious behaviors during online examinations.

## Features

* Head movement detection
* Eye movement monitoring
* Object detection using YOLO
* Detection of phones, books, laptops, and additional persons
* Screenshot capture during suspicious activities
* Alert generation
* Dashboard integration for real-time monitoring

## Technologies Used

* Python
* OpenCV
* MediaPipe
* YOLO (Ultralytics)
* NumPy
* Requests

## Project Structure

ExamCheatingDetection/

* main.py
* requirements.txt
* README.md
* screenshots/
* models/
* cheating_log.json

## Installation

1. Clone the repository

2. Install dependencies

pip install -r requirements.txt

3. Run the application

python main.py

## Team Member Contribution

Kousiq Das

* Webcam monitoring module
* Head movement detection
* Eye tracking implementation
* Object detection integration
* Dashboard alert communication

## Future Improvements

* Mobile camera integration
* Improved eye tracking accuracy
* Reduced false positives
* Multi-camera support
* Better object detection models

## 

Kousiq Das
Sejong University
Capstone Design Project





codesimport cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import time
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import requests
import argparse
import threading

# -----------------------------
# Dashboard setup
# -----------------------------
BASE_URL = "https://reverb-repave-triceps.ngrok-free.dev"
##STUDENT_ID = "S001"
SOURCE_NAME = "Webcam"

# Receive student ID from main system/login
parser = argparse.ArgumentParser()
parser.add_argument("--student-id", default="S001")
args = parser.parse_args()

STUDENT_ID = args.student_id

# -----------------------------
# Time setup
# -----------------------------
# Use Korea local time for screenshot filename, JSON log, and dashboard detail.
LOCAL_TZ = ZoneInfo("Asia/Seoul")

def get_local_now():
    return datetime.now(LOCAL_TZ)

LOG_FILE = "cheating_log.json"
SCREENSHOT_FOLDER = "screenshots"

os.makedirs(SCREENSHOT_FOLDER, exist_ok=True)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump([], f, indent=2)

# -----------------------------
# Behavior timing rules
# -----------------------------
HEAD_SIDE_WARNING_SECONDS = 6.0
HEAD_SIDE_ALERT_SECONDS = 12.0

HEAD_DOWN_WARNING_SECONDS = 4.0
HEAD_DOWN_ALERT_SECONDS = 8.0

EYES_SIDE_WARNING_SECONDS = 5.0
EYES_SIDE_ALERT_SECONDS = 10.0

EYES_DOWN_WARNING_SECONDS = 4.0
EYES_DOWN_ALERT_SECONDS = 8.0

COMBINED_DOWN_ALERT_SECONDS = 5.0

SECOND_PERSON_SECONDS = 3.0
CAMERA_HIDE_SECONDS = 3.0
FACE_PARTIAL_HIDE_SECONDS = 3.0
FACE_MISSING_SECONDS = 5.0
STUDENT_ABSENT_SECONDS = 5.0
FROZEN_FRAME_SECONDS = 4.0

MAX_SCREENSHOTS_PER_POSTURE = 2
POSTURE_REPEAT_ALERT_SECONDS = 10.0
LOG_COOLDOWN = 4

# -----------------------------
# Short-look pattern rules
# -----------------------------
# One short look (3-5 sec) is normal.
# Three repeated short looks in 1 minute will create a dashboard warning.
SHORT_LOOK_MIN_SECONDS = 3.0
SHORT_LOOK_MAX_SECONDS = 5.0
SHORT_LOOK_LIMIT = 3
SHORT_LOOK_WINDOW_SECONDS = 60

# -----------------------------
# Global states
# -----------------------------
posture_tracking = {}
short_look_events = {}
active_postures = {}
last_logged_event = ""
last_logged_time = 0

second_person_start_time = None
camera_hide_start_time = None
face_partial_hide_start_time = None
face_missing_start_time = None
student_absent_start_time = None
frozen_frame_start_time = None
previous_gray_frame = None

screen_warning_text = "Normal"
risk_score = 0


# -----------------------------
# Dashboard alert sender
# -----------------------------
def send_alert(student_id, alert_type, severity, detail, confidence, image_path=None, alert_timestamp=None):
    headers = {"ngrok-skip-browser-warning": "true"}
    if alert_timestamp is None:
        alert_timestamp = get_local_now().isoformat(timespec="seconds")

    if image_path and Path(image_path).exists():
        url = f"{BASE_URL}/api/alert/image"

        try:
            with open(image_path, "rb") as img_file:
                files = {"image": (Path(image_path).name, img_file, "image/jpeg")}
                data = {
                    "source": SOURCE_NAME,
                    "student_id": student_id,
                    "type": alert_type,
                    "severity": severity,
                    "detail": detail,
                    "confidence": str(confidence),
                    "timestamp": alert_timestamp,
                    "client_timestamp": alert_timestamp,
                    "timezone": "Asia/Seoul"
                }

                response = requests.post(
                    url,
                    data=data,
                    files=files,
                    headers=headers,
                    timeout=2
                )

                if response.ok:
                    print(f"[OK] Alert WITH IMAGE sent: {alert_type}")
                else:
                    print(f"[ERROR] Dashboard failed ({response.status_code}): {response.text[:200]}")

        except Exception as e:
            print(f"[ERROR] Could not send image alert: {e}")


# -----------------------------
# Log + screenshot + dashboard
# -----------------------------
def log_event(event_type, confidence, frame, severity, detail, posture="UNKNOWN"):
    global last_logged_event, last_logged_time

    current_time = time.time()

    if event_type == last_logged_event and current_time - last_logged_time < LOG_COOLDOWN:
        return

    event_time = get_local_now()
    timestamp = event_time.strftime("%Y-%m-%d %H:%M:%S")
    filename_time = event_time.strftime("%Y%m%d_%H%M%S")
    alert_timestamp = event_time.isoformat(timespec="seconds")

    screenshot_path = os.path.join(
        SCREENSHOT_FOLDER,
        f"{event_type}_{filename_time}.jpg"
    )

    cv2.imwrite(screenshot_path, frame)

    full_detail = f"Time: {timestamp} KST | Posture/Status: {posture} | {detail}"

    with open(LOG_FILE, "r", encoding="utf-8") as f:
        logs = json.load(f)

    logs.append({
        "student_id": STUDENT_ID,
        "source": "webcam",
        "event_type": event_type,
        "severity": severity,
        "confidence": round(confidence, 2),
        "posture": posture,
        "detail": full_detail,
        "timestamp": timestamp,
        "screenshot": screenshot_path
    })

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)

    print(f"[LOGGED] {event_type} | {full_detail}")

    threading.Thread(
        target=send_alert,
        args=(
            STUDENT_ID,
            event_type,
            severity,
            full_detail,
            round(confidence, 2),
            screenshot_path,
            alert_timestamp
        ),
        daemon=True
    ).start()

    last_logged_event = event_type
    last_logged_time = current_time


# -----------------------------
# Rules for realistic behavior
# -----------------------------
def get_posture_rule(category, posture):
    """
    Returns warning_seconds, alert_seconds.
    Warning = only screen warning.
    Alert = screenshot + dashboard.
    """

    if category == "head":
        if posture == "DOWN":
            return HEAD_DOWN_WARNING_SECONDS, HEAD_DOWN_ALERT_SECONDS
        elif posture in ["LEFT", "RIGHT", "UP"]:
            return HEAD_SIDE_WARNING_SECONDS, HEAD_SIDE_ALERT_SECONDS
        else:
            return 6.0, 12.0

    if category == "eyes":
        if posture == "EYES DOWN":
            return EYES_DOWN_WARNING_SECONDS, EYES_DOWN_ALERT_SECONDS
        elif posture in ["EYES LEFT", "EYES RIGHT", "EYES UP"]:
            return EYES_SIDE_WARNING_SECONDS, EYES_SIDE_ALERT_SECONDS
        else:
            return 5.0, 10.0

    if category == "combined":
        return 3.0, COMBINED_DOWN_ALERT_SECONDS

    return 5.0, 10.0


def track_posture_behavior(category, posture, frame):
    """
    Short movement = normal.
    Medium movement = screen warning only.
    Long movement = dashboard alert.
    Repeated same posture = stronger alert.
    """

    global posture_tracking, screen_warning_text, risk_score

    current_time = time.time()
    clock_time = get_local_now().strftime("%H:%M:%S")

    ignore_postures = [
        "CENTER",
        "EYES CENTER",
        "NO PERSON",
        "NO FACE",
        "EYES UNKNOWN"
    ]

    if posture in ignore_postures or posture.startswith("Calibrating"):
        return

    key = f"{category}_{posture}"

    if key not in posture_tracking:
        posture_tracking[key] = {
            "start_time": current_time,
            "last_screenshot_time": 0,
            "screenshot_count": 0,
            "screenshot_times": []
        }

    duration = current_time - posture_tracking[key]["start_time"]
    warning_seconds, alert_seconds = get_posture_rule(category, posture)

    # Medium movement: only local screen warning, no dashboard
    if warning_seconds <= duration < alert_seconds:
        screen_warning_text = f"Observe: {category.upper()} {posture} for {duration:.1f}s"
        risk_score = max(risk_score, 35)
        return

    # Long movement: dashboard alert
    if duration >= alert_seconds:
        screenshot_count = posture_tracking[key]["screenshot_count"]
        last_ss_time = posture_tracking[key]["last_screenshot_time"]

        if screenshot_count >= MAX_SCREENSHOTS_PER_POSTURE:
            return

        can_take_first = screenshot_count == 0
        can_take_repeat = (
            screenshot_count > 0
            and current_time - last_ss_time >= POSTURE_REPEAT_ALERT_SECONDS
        )

        if can_take_first or can_take_repeat:
            posture_tracking[key]["screenshot_count"] += 1
            posture_tracking[key]["last_screenshot_time"] = current_time
            posture_tracking[key]["screenshot_times"].append(clock_time)

            ss_number = posture_tracking[key]["screenshot_count"]
            all_times = ", ".join(posture_tracking[key]["screenshot_times"])

            severity = "medium" if ss_number == 1 else "high"
            confidence = min(0.95, 0.65 + duration * 0.03)

            risk_score = max(risk_score, 70 if ss_number == 1 else 85)

            safe_posture = posture.replace(" ", "_").replace("+", "plus")

            log_event(
                event_type=f"{category}_{safe_posture}_alert_{ss_number}",
                confidence=confidence,
                frame=frame,
                severity=severity,
                posture=f"{category.upper()} {posture}",
                detail=(
                    f"{category.upper()} {posture} detected {ss_number} time at {clock_time}. "
                    f"Duration: {duration:.1f} seconds. "
                    f"All screenshot times: {all_times}. "
                    f"Short normal movement was ignored before alert."
                )
            )


def reset_center_postures(category):
    global posture_tracking

    keys_to_delete = []

    for key in posture_tracking:
        if key.startswith(category + "_"):
            keys_to_delete.append(key)

    for key in keys_to_delete:
        del posture_tracking[key]



# -----------------------------
# Short-look pattern tracking
# -----------------------------
def record_short_look(category, posture, duration, frame):
    """
    Records short movements like looking RIGHT for 3-5 seconds.
    One short look is treated as normal.
    Three repeated short looks within 1 minute become a dashboard warning.
    """

    global short_look_events, screen_warning_text, risk_score

    current_time = time.time()
    clock_time = get_local_now().strftime("%H:%M:%S")
    key = f"{category}_{posture}"

    if SHORT_LOOK_MIN_SECONDS <= duration <= SHORT_LOOK_MAX_SECONDS:
        if key not in short_look_events:
            short_look_events[key] = []

        short_look_events[key].append(current_time)

        # Keep only short looks within the last 1 minute
        short_look_events[key] = [
            t for t in short_look_events[key]
            if current_time - t <= SHORT_LOOK_WINDOW_SECONDS
        ]

        count = len(short_look_events[key])

        # 1st short look = ignored as normal behavior
        # 2nd short look = local screen warning only
        # 3rd short look in 1 minute = dashboard warning
        if count == 2:
            screen_warning_text = (
                f"Observe: repeated short {category.upper()} {posture} "
                f"{count} times within 1 min"
            )
            risk_score = max(risk_score, 40)

        if count >= SHORT_LOOK_LIMIT:
            safe_posture = posture.replace(" ", "_").replace("+", "plus")

            log_event(
                event_type=f"repeated_short_{category}_{safe_posture}",
                confidence=0.75,
                frame=frame,
                severity="medium",
                posture=f"{category.upper()} {posture}",
                detail=(
                    f"{category.upper()} {posture} short movement repeated {count} times "
                    f"within {SHORT_LOOK_WINDOW_SECONDS} seconds. "
                    f"Last duration: {duration:.1f}s at {clock_time}. "
                    f"Repeated side-checking behavior detected."
                )
            )

            # Reset after sending dashboard alert so professor does not get too many alerts
            short_look_events[key] = []


def update_short_posture_tracker(category, posture, frame):
    """
    Starts timing a posture when it moves away from center.
    When the student returns to center, it checks whether it was a short look.
    """

    global active_postures

    current_time = time.time()

    ignore_postures = [
        "CENTER",
        "EYES CENTER",
        "NO PERSON",
        "NO FACE",
        "EYES UNKNOWN"
    ]

    key = f"{category}_active"

    # Suspicious posture starts or continues
    if posture not in ignore_postures and not posture.startswith("Calibrating"):
        if key not in active_postures:
            active_postures[key] = {
                "posture": posture,
                "start_time": current_time
            }

        # If posture changes, record the previous short movement first
        elif active_postures[key]["posture"] != posture:
            old_posture = active_postures[key]["posture"]
            old_duration = current_time - active_postures[key]["start_time"]

            record_short_look(category, old_posture, old_duration, frame)

            active_postures[key] = {
                "posture": posture,
                "start_time": current_time
            }

    # Student returned to center/normal
    else:
        if key in active_postures:
            old_posture = active_postures[key]["posture"]
            old_duration = current_time - active_postures[key]["start_time"]

            record_short_look(category, old_posture, old_duration, frame)

            del active_postures[key]


# -----------------------------
# MediaPipe + YOLO setup
# -----------------------------
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

model = YOLO("yolo11s.pt")

# -----------------------------
# Head calibration
# -----------------------------
calibration_frames = 30
frame_count = 0
neutral_x_values = []
neutral_y_values = []
neutral_x = None
neutral_y = None

LEFT_RIGHT_THRESHOLD = 0.04
UP_DOWN_THRESHOLD = 0.05


def get_head_direction(norm_x, norm_y, neutral_x, neutral_y):
    dx = norm_x - neutral_x
    dy = norm_y - neutral_y

    if dx < -LEFT_RIGHT_THRESHOLD:
        horizontal = "LEFT"
    elif dx > LEFT_RIGHT_THRESHOLD:
        horizontal = "RIGHT"
    else:
        horizontal = "CENTER"

    if dy < -UP_DOWN_THRESHOLD:
        vertical = "UP"
    elif dy > UP_DOWN_THRESHOLD:
        vertical = "DOWN"
    else:
        vertical = "CENTER"

    if horizontal == "CENTER" and vertical == "CENTER":
        return "CENTER"
    elif horizontal != "CENTER" and vertical != "CENTER":
        return f"{horizontal} + {vertical}"
    elif horizontal != "CENTER":
        return horizontal
    else:
        return vertical


def get_eye_direction(face_landmarks):
    try:
        right_eye_left = face_landmarks[33]
        right_eye_right = face_landmarks[133]
        right_eye_top = face_landmarks[159]
        right_eye_bottom = face_landmarks[145]
        right_iris = face_landmarks[468]

        left_eye_left = face_landmarks[362]
        left_eye_right = face_landmarks[263]
        left_eye_top = face_landmarks[386]
        left_eye_bottom = face_landmarks[374]
        left_iris = face_landmarks[473]

        right_eye_width = right_eye_right.x - right_eye_left.x
        left_eye_width = left_eye_right.x - left_eye_left.x
        right_eye_height = right_eye_bottom.y - right_eye_top.y
        left_eye_height = left_eye_bottom.y - left_eye_top.y

        if (
            abs(right_eye_width) < 0.001 or
            abs(left_eye_width) < 0.001 or
            abs(right_eye_height) < 0.001 or
            abs(left_eye_height) < 0.001
        ):
            return "EYES UNKNOWN", 0.0, 0.0

        right_h_ratio = (right_iris.x - right_eye_left.x) / right_eye_width
        left_h_ratio = (left_iris.x - left_eye_left.x) / left_eye_width
        right_v_ratio = (right_iris.y - right_eye_top.y) / right_eye_height
        left_v_ratio = (left_iris.y - left_eye_top.y) / left_eye_height

        horizontal_ratio = (right_h_ratio + left_h_ratio) / 2
        vertical_ratio = (right_v_ratio + left_v_ratio) / 2

        if vertical_ratio > 0.65:
            return "EYES DOWN", horizontal_ratio, vertical_ratio
        elif vertical_ratio < 0.35:
            return "EYES UP", horizontal_ratio, vertical_ratio
        elif horizontal_ratio < 0.38:
            return "EYES LEFT", horizontal_ratio, vertical_ratio
        elif horizontal_ratio > 0.62:
            return "EYES RIGHT", horizontal_ratio, vertical_ratio
        else:
            return "EYES CENTER", horizontal_ratio, vertical_ratio

    except Exception:
        return "EYES UNKNOWN", 0.0, 0.0


def get_camera_block_status(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    dark_ratio = np.sum(gray < 40) / gray.size
    bright_ratio = np.sum(gray > 245) / gray.size

    if brightness < 35:
        return True, "FULL_DARK_CAMERA_BLOCK"

    if blur_score < 15:
        return True, "BLURRY_CAMERA_BLOCK"

    if dark_ratio > 0.35:
        return True, "PARTIAL_DARK_CAMERA_BLOCK"

    if bright_ratio > 0.55:
        return True, "PARTIAL_BRIGHT_CAMERA_BLOCK"

    return False, "CAMERA_CLEAR"


def is_frame_frozen(current_gray, previous_gray):
    if previous_gray is None:
        return False

    current_small = cv2.resize(current_gray, (160, 90))
    previous_small = cv2.resize(previous_gray, (160, 90))

    difference = cv2.absdiff(current_small, previous_small)
    mean_difference = np.mean(difference)

    return mean_difference < 1.0


# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()


while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (1200, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    h, w, _ = frame.shape
    current_time = time.time()

    screen_warning_text = "Normal"
    risk_score = 0

    head_direction = "NO PERSON"
    eye_direction = "NO FACE"
    horizontal_ratio = 0.0
    vertical_ratio = 0.0
    person_count = 0

    # -----------------------------
    # Head detection
    # -----------------------------
    results_pose = pose.process(rgb)
    pose_detected = results_pose.pose_landmarks is not None

    if results_pose.pose_landmarks:
        landmarks = results_pose.pose_landmarks.landmark

        nose = landmarks[mp_pose.PoseLandmark.NOSE]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        mp_drawing.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2

        norm_x = nose.x - shoulder_center_x
        norm_y = nose.y - shoulder_center_y

        if frame_count < calibration_frames:
            neutral_x_values.append(norm_x)
            neutral_y_values.append(norm_y)
            frame_count += 1
            head_direction = f"Calibrating... {calibration_frames - frame_count}"

            if frame_count == calibration_frames:
                neutral_x = np.mean(neutral_x_values)
                neutral_y = np.mean(neutral_y_values)
                print("Calibration complete")

        else:
            head_direction = get_head_direction(norm_x, norm_y, neutral_x, neutral_y)

        cv2.circle(frame, (int(nose.x * w), int(nose.y * h)), 6, (0, 255, 0), -1)

    # -----------------------------
    # Eye detection
    # -----------------------------
    face_results = face_mesh.process(rgb)
    face_detected = face_results.multi_face_landmarks is not None

    if face_results.multi_face_landmarks:
        face_landmarks = face_results.multi_face_landmarks[0].landmark
        eye_direction, horizontal_ratio, vertical_ratio = get_eye_direction(face_landmarks)

        try:
            right_iris = face_landmarks[468]
            left_iris = face_landmarks[473]

            cv2.circle(frame, (int(right_iris.x * w), int(right_iris.y * h)), 3, (0, 255, 255), -1)
            cv2.circle(frame, (int(left_iris.x * w), int(left_iris.y * h)), 3, (0, 255, 255), -1)
        except Exception:
            pass

    # -----------------------------
    # Short movement pattern tracking
    # -----------------------------
    # Example:
    # Head RIGHT 3-5 sec once = ignored
    # Head RIGHT 3-5 sec three times within 1 minute = dashboard warning
    update_short_posture_tracker("head", head_direction, frame)
    update_short_posture_tracker("eyes", eye_direction, frame)

    # -----------------------------
    # Realistic posture behavior
    # -----------------------------
    if (
        head_direction not in ["CENTER", "NO PERSON"]
        and not head_direction.startswith("Calibrating")
    ):
        track_posture_behavior("head", head_direction, frame)
    else:
        reset_center_postures("head")

    if eye_direction not in ["EYES CENTER", "NO FACE", "EYES UNKNOWN"]:
        track_posture_behavior("eyes", eye_direction, frame)
    else:
        reset_center_postures("eyes")

    # Strong combined alert only when head and eyes are both down/suspicious
    if (
        head_direction == "DOWN"
        and eye_direction == "EYES DOWN"
        and not head_direction.startswith("Calibrating")
    ):
        track_posture_behavior("combined", "HEAD_DOWN_AND_EYES_DOWN", frame)
    else:
        reset_center_postures("combined")

    # -----------------------------
    # Second person detection
    # -----------------------------
    yolo_results = model(frame, conf=0.45, imgsz=640, classes=[0], verbose=False)

    for result in yolo_results:
        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            box_area = (x2 - x1) * (y2 - y1)
            frame_area = w * h
            center_x = (x1 + x2) / 2

            if conf < 0.60:
                continue

            if box_area < frame_area * 0.06:
                continue

            if center_x < w * 0.05 or center_x > w * 0.95:
                continue

            person_count += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"person {conf:.2f}", (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    if person_count > 1:
        if second_person_start_time is None:
            second_person_start_time = current_time

        second_person_duration = current_time - second_person_start_time

        if second_person_duration > SECOND_PERSON_SECONDS:
            log_event(
                event_type="extra_person_detected",
                confidence=0.92,
                frame=frame,
                severity="high",
                posture="SECOND_PERSON",
                detail=f"Second person detected for {second_person_duration:.1f} seconds"
            )
    else:
        second_person_start_time = None

    # -----------------------------
    # Camera block detection
    # -----------------------------
    camera_blocked, camera_block_posture = get_camera_block_status(frame)

    if camera_blocked:
        if camera_hide_start_time is None:
            camera_hide_start_time = current_time

        camera_hide_duration = current_time - camera_hide_start_time

        if camera_hide_duration > CAMERA_HIDE_SECONDS:
            log_event(
                event_type="camera_hidden_or_partially_blocked",
                confidence=0.90,
                frame=frame,
                severity="high",
                posture=camera_block_posture,
                detail=f"Camera blocked status '{camera_block_posture}' for {camera_hide_duration:.1f} seconds"
            )
    else:
        camera_hide_start_time = None

    # -----------------------------
    # Face hidden but body visible
    # -----------------------------
    if not face_detected and pose_detected:
        if face_partial_hide_start_time is None:
            face_partial_hide_start_time = current_time

        face_partial_hide_duration = current_time - face_partial_hide_start_time

        if face_partial_hide_duration > FACE_PARTIAL_HIDE_SECONDS:
            log_event(
                event_type="face_partially_hidden",
                confidence=0.86,
                frame=frame,
                severity="high",
                posture="FACE_HIDDEN_BODY_VISIBLE",
                detail=f"Face hidden but body/pose visible for {face_partial_hide_duration:.1f} seconds"
            )
    else:
        face_partial_hide_start_time = None

    # -----------------------------
    # Face missing
    # -----------------------------
    if not face_detected:
        if face_missing_start_time is None:
            face_missing_start_time = current_time

        face_missing_duration = current_time - face_missing_start_time

        if face_missing_duration > FACE_MISSING_SECONDS:
            log_event(
                event_type="face_not_visible",
                confidence=0.88,
                frame=frame,
                severity="high",
                posture="FACE_NOT_VISIBLE",
                detail=f"Face not visible for {face_missing_duration:.1f} seconds"
            )
    else:
        face_missing_start_time = None

    # -----------------------------
    # Student absent
    # -----------------------------
    if not face_detected and not pose_detected:
        if student_absent_start_time is None:
            student_absent_start_time = current_time

        absent_duration = current_time - student_absent_start_time

        if absent_duration > STUDENT_ABSENT_SECONDS:
            log_event(
                event_type="student_absent",
                confidence=0.93,
                frame=frame,
                severity="high",
                posture="STUDENT_ABSENT",
                detail=f"Student absent from camera for {absent_duration:.1f} seconds"
            )
    else:
        student_absent_start_time = None

    # -----------------------------
    # Frozen camera
    # -----------------------------
    if is_frame_frozen(gray, previous_gray_frame):
        if frozen_frame_start_time is None:
            frozen_frame_start_time = current_time

        frozen_duration = current_time - frozen_frame_start_time

        if frozen_duration > FROZEN_FRAME_SECONDS:
            log_event(
                event_type="camera_frame_frozen",
                confidence=0.90,
                frame=frame,
                severity="high",
                posture="CAMERA_FRAME_FROZEN",
                detail=f"Camera frame appears frozen for {frozen_duration:.1f} seconds"
            )
    else:
        frozen_frame_start_time = None

    previous_gray_frame = gray.copy()

    # -----------------------------
    # Display
    # -----------------------------
    cv2.putText(frame, f"Head: {head_direction}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    cv2.putText(frame, f"Eyes: {eye_direction}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.putText(frame, f"Persons: {person_count}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2)

    cv2.putText(frame, f"Warning: {screen_warning_text}", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.putText(frame, f"Risk Score: {risk_score}", (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    cv2.putText(frame, "ESC = Exit", (20, 215),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    cv2.imshow("Realistic Exam Monitoring System", frame)



    cv2.rectangle(frame, (20, 230), (240, 265), (0, 0, 0), -1)

    cv2.putText(frame, f"ID: {STUDENT_ID}", (30, 255),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Realistic Exam Monitoring System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()