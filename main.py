import cv2
import numpy as np
from collections import deque
import time
import sounddevice as sd
from scipy.io.wavfile import write
import sys
import select
import termios
import tty
from transcribe import process_audio_file

from bpm import (
    create_signal_buffers as create_hr_buffers,
    update_signal_buffers as update_hr_buffers,
    compute_final_bpm,
    BUFFER_SIZE
)

from detector import is_lying
from scipy.signal import butter, lfilter

# -----------------------------
# AUDIO
# -----------------------------
SAMPLE_RATE = 44100
recording = False
frames = []

# Store terminal settings
old_settings = termios.tcgetattr(sys.stdin)

# -----------------------------
# PARAMETERS
# -----------------------------
FPS_SMOOTHING = 0.9
REGIONS = ["forehead", "left_cheek", "right_cheek", "nose_bridge"]

# Heart rate signal buffers
hr_signal_buffers = create_hr_buffers(REGIONS)

# SpO2 signal buffers
def create_spo2_buffers(regions):
    return {r: {"red": deque(maxlen=BUFFER_SIZE), "green": deque(maxlen=BUFFER_SIZE)} for r in regions}

spo2_signal_buffers = create_spo2_buffers(REGIONS)

time_buffer = deque(maxlen=BUFFER_SIZE)
heart_rate_readings = deque(maxlen=30)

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
        "right_cheek": (x + int(w*0.65), y + int(h*0.5), int(w*0.15), int(h*0.125)),
        "nose_bridge": (x + int(w*0.4625), y + int(h*0.4), int(w*0.075), int(h*0.15)),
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
# SpO2 ESTIMATION
# -----------------------------
def estimate_spo2(red_signal, green_signal):
    red_signal = np.array(red_signal)
    green_signal = np.array(green_signal)
    if len(red_signal) < 2 or len(green_signal) < 2:
        return None
    red_ac = red_signal - np.mean(red_signal)
    green_ac = green_signal - np.mean(green_signal)
    red_ratio = np.std(red_ac) / np.mean(red_signal)
    green_ratio = np.std(green_ac) / np.mean(green_signal)
    if green_ratio == 0:
        return None
    R = red_ratio / green_ratio
    spo2 = 110 - 25 * R
    return np.clip(spo2, 70, 100)

def update_spo2_buffers(signal_buffers, region, red_val, green_val):
    signal_buffers[region]["red"].append(red_val)
    signal_buffers[region]["green"].append(green_val)

def compute_final_spo2(signal_buffers, regions):
    spo2_estimates = []
    for region in regions:
        red_signal = signal_buffers[region]["red"]
        green_signal = signal_buffers[region]["green"]
        if len(red_signal) == BUFFER_SIZE:
            spo2 = estimate_spo2(red_signal, green_signal)
            if spo2 is not None:
                spo2_estimates.append(spo2)
    if len(spo2_estimates) == 0:
        return None
    return np.mean(spo2_estimates)

# -----------------------------
# AUDIO CALLBACK
# -----------------------------
def callback(indata, frame_count, time_info, status):
    global frames
    if recording:
        frames.append(indata.copy())

# -----------------------------
# KEY PRESS CHECK
# -----------------------------
def key_pressed():
    return select.select([sys.stdin], [], [], 0)[0]

# -----------------------------
# MAIN LOOP
# -----------------------------
count = 0
tty.setcbreak(sys.stdin.fileno())
stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback)
stream.start()

print("Press 'a' to start recording")
print("Press 's' to stop recording and save recording.wav")
print("Press 'q' to quit")

try:
    while True:
        # -----------------------------
        # HANDLE KEY PRESS
        # -----------------------------
        if key_pressed():
            key = sys.stdin.read(1)
            if key == "a" and not recording:
                frames = []
                recording = True
                print("Recording started...")
            elif key == "s" and recording:
                recording = False
                print("Recording stopped. Saving file...")
                if frames:
                    audio = np.concatenate(frames, axis=0)
                    write("recording.wav", SAMPLE_RATE, audio)
                    print("Saved as recording.wav")

                    # call the processing function
                    audio_result = process_audio_file("recording.wav")
                    # facial_result = ...
                    # variability_result = ...

                    # is_lying(audio_result, facial_result, heart_rate_readings, variability_result)
                else:
                    print("No audio captured.")
            elif key == "q":
                print("Exiting...")
                break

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
                rx, ry, rw, rh = roi
                cv2.rectangle(frame, (rx,ry), (rx+rw, ry+rh), (255,0,0), 1)

            time_buffer.append(current_time)
            break  # only first face

        # -----------------------------
        # COMPUTE HR AND SpO2
        # -----------------------------
        final_bpm = compute_final_bpm(hr_signal_buffers, time_buffer, REGIONS, heart_rate_readings)
        final_spo2 = compute_final_spo2(spo2_signal_buffers, REGIONS)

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
    stream.stop()
    stream.close()
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
    cap.release()
    cv2.destroyAllWindows()