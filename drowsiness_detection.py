# Import the necessary packages
import datetime as dt
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from EAR_calculator import *
from imutils import face_utils
from imutils.video import VideoStream
from matplotlib import style
import imutils
import dlib
import time
import argparse
import cv2
from playsound import playsound
from scipy.spatial import distance as dist
import os
import numpy as np
import pandas as pd
from datetime import datetime
import requests
import geocoder
import serial
import threading # <--- NEW: To prevent video freezing

style.use('fivethirtyeight')

# ================= TELEGRAM CONFIGURATION =================
# ⚠ SECURITY WARNING: You posted your real token. 
# You should regenerate it in BotFather later for safety.
TELEGRAM_TOKEN = "8350784609:AAEbNORxEGBgRf0ishkEf4zUm_gZNZgh9zg" 
CHAT_ID = "2124102148"

# Cooldown timer to prevent spamming Telegram (in seconds)
ALERT_COOLDOWN = 15 
last_alert_time = 0

def send_telegram_alert(alert_type):
    global last_alert_time
    
    # Check if we are in the cooldown period
    if time.time() - last_alert_time < ALERT_COOLDOWN:
        return

    # Update timer immediately to prevent multiple threads from entering
    last_alert_time = time.time()

    print("[INFO] Sending Telegram Alert...")
    
    try:
        # 1. Get Location (IP Based)
        g = geocoder.ip('me')
        if g.latlng:
            lat, lng = g.latlng
            # Create Google Maps Link
            map_link = f"https://www.google.com/maps/search/?api=1&query={lat},{lng}"
            location_text = f"Live Location: {map_link}"
        else:
            location_text = "Location: Unable to fetch GPS coordinates."

        # 2. Prepare Message
        message = (
            f"🚨 EMERGENCY ALERT 🚨\n\n"
            f"Type: {alert_type}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}\n"
            f"{location_text}"
        )

        # 3. Send via Telegram API
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {
            "chat_id": CHAT_ID,
            "text": message
        }
        requests.post(url, data=payload)
        print("[SUCCESS] Telegram sent!")
        
    except Exception as e:
        print(f"[ERROR] Failed to send Telegram: {e}")

# Helper function to start telegram in background
def start_telegram_thread(alert_message):
    t = threading.Thread(target=send_telegram_alert, args=(alert_message,))
    t.daemon = True # Kills thread if main program closes
    t.start()
# ==========================================================

# Creating the dataset
def assure_path_exists(path):
    dir = os.path.dirname(path)
    if not os.path.exists(dir):
        os.makedirs(dir)

# all eye and mouth aspect ratio with time
ear_list = []
mar_list = []
ts = []

# Construct the argument parser and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-p", "--shape_predictor", required=True, help="path to dlib's facial landmark predictor")
ap.add_argument("-r", "--picamera", type=int, default=-1, help="whether raspberry pi camera shall be used or not")
args = vars(ap.parse_args())

EAR_THRESHOLD = 0.2
CONSECUTIVE_FRAMES = 10
MAR_THRESHOLD = 20

BLINK_COUNT = 0
FRAME_COUNT = 0
mobile_usage_count = 0

print("[INFO] Loading the predictor.....")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(args["shape_predictor"])

(lstart, lend) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rstart, rend) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mstart, mend) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

print("[INFO] Loading Camera.....")
vs = VideoStream(usePiCamera=args["picamera"] > 0).start()
time.sleep(2)

# --- HARDWARE CONNECTION ---
try:
    # ⚠ CHECK YOUR COM PORT! (Device Manager -> Ports)
    arduino = serial.Serial('COM7', 115200, timeout=1) 
    time.sleep(2)
    print("[INFO] Hardware Connected!")
except:
    print("[WARN] Hardware NOT connected. Running in simulation mode.")
    arduino = None
# ---------------------------

assure_path_exists("dataset/")
count_sleep = 0
count_yawn = 0

# Import YOLO for cell phone detection
net = cv2.dnn.readNet('dnn_model/yolov4-tiny.weights', 'dnn_model/yolov4-tiny.cfg')
classes = []
with open("dnn_model/coco.txt", "r") as f:
    classes = f.read().splitlines()
cell_phone_class_index = classes.index("cell phone")

font = cv2.FONT_HERSHEY_PLAIN
colors = np.random.uniform(0, 255, size=(100, 3))

while True:
    frame = vs.read()
    
    if frame is None:
        continue

    cv2.putText(frame, "PRESS 'Q' TO EXIT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 3)
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(frame, 1)

    for (i, rect) in enumerate(rects):
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        (x, y, w, h) = face_utils.rect_to_bb(rect)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, "Driver", (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        leftEye = shape[lstart:lend]
        rightEye = shape[rstart:rend]
        mouth = shape[mstart:mend]
        
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        EAR = (leftEAR + rightEAR) / 2.0
        
        ear_list.append(EAR)
        ts.append(dt.datetime.now().strftime('%H:%M'))
        
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [mouth], -1, (0, 255, 0), 1)

        MAR = mouth_aspect_ratio(mouth)
        mar_list.append(MAR / 10)

        # --- DROWSINESS CHECK (EYES) ---
        if EAR < EAR_THRESHOLD:
            FRAME_COUNT += 1
            cv2.drawContours(frame, [leftEyeHull], -1, (0, 0, 255), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 0, 255), 1)

            if FRAME_COUNT >= CONSECUTIVE_FRAMES:
                count_sleep += 1

                # 1. Send Telegram (Background Thread)
                start_telegram_thread("DROWSINESS (SLEEP)")

                # 2. Send to Arduino
                if arduino: arduino.write(b'S')

                cv2.putText(frame, "DROWSINESS ALERT! (EYES CLOSED)", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imwrite("dataset/frame_sleep%d.jpg" % count_sleep, frame)
                playsound('sound files/alarm.mp3')
                playsound('sound files/warning.mp3')
                
        else:    
            FRAME_COUNT = 0
            # Send 'O' only if not sleeping (we will check phone later)
            if arduino: arduino.write(b'O')

        # --- YAWN CHECK ---
        if MAR > MAR_THRESHOLD:
            count_yawn += 1
            
            start_telegram_thread("DROWSINESS (YAWN)")
            if arduino: arduino.write(b'S')

            cv2.drawContours(frame, [mouth], -1, (0, 0, 255), 1)
            cv2.putText(frame, "DROWSINESS ALERT! (YAWN)", (60, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite("dataset/frame_yawn%d.jpg" % count_yawn, frame)
            playsound('sound files/alarm.mp3')
            playsound('sound files/warning_yawn.mp3')

    # --- CELL PHONE DETECTION ---
    height, width, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), (0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    layerOutputs = net.forward(net.getUnconnectedOutLayersNames())

    boxes = []
    confidences = []
    class_ids = []

    for output in layerOutputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            if confidence > 0.2 and class_id == cell_phone_class_index:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.2, 0.4)

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = str(round(confidences[i], 2))
            color = colors[i]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label + " " + confidence, (x, y + 20), font, 2, (255, 255, 255), 2)
            
            if label == "cell phone":
                mobile_usage_count += 1
                
                # Send Signals
                if arduino: arduino.write(b'P')
                start_telegram_thread("MOBILE PHONE DETECTED")

                cv2.imwrite("dataset/frame_mobile_usage%d.jpg" % mobile_usage_count, frame)
                playsound('sound files/mobwarn.mp3')
            
    cv2.imshow("Output", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break