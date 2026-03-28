import cv2
import numpy as np
from collections import deque
import time

from bpm import (
    create_signal_buffers as create_hr_buffers,
    update_signal_buffers as update_hr_buffers,
    compute_final_bpm,
    BUFFER_SIZE
)
from spo2 import (
    compute_final_spo2,
    update_spo2_buffers
)

from consts import (
    BUFFER_SIZE,
    MAX_HZ,
    MIN_HZ
)

# -----------------------------
# AUDIO
# -----------------------------
SAMPLE_RATE = 44100
recording = False
frames = []

# -----------------------------
# PARAMETERS
# -----------------------------
FPS_SMOOTHING = 0.9
REGIONS = ["forehead", "left_cheek", "right_cheek"]

# Heart rate signal buffers
hr_signal_buffers = create_hr_buffers(REGIONS)

# SpO2 signal buffers
def create_spo2_buffers(regions):
    return {r: {"red": deque(maxlen=BUFFER_SIZE), "green": deque(maxlen=BUFFER_SIZE)} for r in regions}

spo2_signal_buffers = create_spo2_buffers(REGIONS)

time_buffer = deque(maxlen=BUFFER_SIZE)

heart_rate_readings = deque(maxlen=30)
spo2_readings = deque(maxlen=30)

# -----------------------------
# FACE DETECTOR
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
fps = 30
last_time = time.time()

# -----------------------------
# ROI & SIGNAL EXTRACTION
# -----------------------------
def get_rois(frame, face):
    x, y, w, h = face
    rois = {
        "forehead": (x + int(w*0.3), y + int(h*0.05), int(w*0.4), int(h*0.15)),
        "left_cheek": (x + int(w*0.2), y + int(h*0.5), int(w*0.15), int(h*0.125)),
        "right_cheek": (x + int(w*0.65), y + int(h*0.5), int(w*0.15), int(h*0.125))
    }
    return rois

def extract_signals(frame, roi):
    x, y, w, h = roi
    patch = frame[y:y+h, x:x+w]
    if patch.size == 0:
        return None, None
    red_mean = np.mean(patch[:, :, 2])
    green_mean = np.mean(patch[:, :, 1])
    return red_mean, green_mean

# -----------------------------
# MAIN LOOP
# -----------------------------
count = 0

def compute_fft(signal, fps):

    signal = np.array(signal)
    signal = signal - np.mean(signal)

    n = len(signal)

    fft = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0/fps)

    power = np.abs(fft)

    mask = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)

    return freqs[mask], power[mask]

try:
    while True:

        # -----------------------------
        # VIDEO CAPTURE
        # -----------------------------
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        dt = current_time - last_time
        last_time = current_time
        if dt > 0:
            fps = FPS_SMOOTHING * fps + (1-FPS_SMOOTHING) * (1/dt)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for face in faces:
            rois = get_rois(frame, face)
            x, y, w, h = face
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

            for region, roi in rois.items():
                red_signal, green_signal = extract_signals(frame, roi)
                if red_signal is not None and green_signal is not None:
                    update_hr_buffers(hr_signal_buffers, region, green_signal)  # heart rate uses green
                    update_spo2_buffers(spo2_signal_buffers, region, red_signal, green_signal)
                    # if count % 10 == 0:
                    #     update_plots(hr_signal_buffers, spo2_signal_buffers)
                rx, ry, rw, rh = roi
                cv2.rectangle(frame, (rx,ry), (rx+rw, ry+rh), (255,0,0), 1)

            time_buffer.append(current_time)
            break # only handle one face

        # -----------------------------
        # COMPUTE HR AND SpO2
        # -----------------------------
        final_bpm = compute_final_bpm(hr_signal_buffers, time_buffer, REGIONS, heart_rate_readings)
        final_spo2 = compute_final_spo2(spo2_signal_buffers, REGIONS, spo2_readings)

        # -----------------------------
        # DISPLAY INFO
        # -----------------------------
        count += 1
        cv2.putText(frame, f"Frame Count: {count}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (30,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        if final_bpm is not None:
            cv2.putText(frame, f"Heart Rate: {int(final_bpm)} BPM", (30,130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        if final_spo2 is not None:
            cv2.putText(frame, f"SpO2: {int(final_spo2)}%", (30,170), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Multi-Region rPPG + SpO2", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()