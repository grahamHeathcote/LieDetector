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
    create_signal_buffers,
    update_signal_buffer,
    compute_final_bpm,
    BUFFER_SIZE
)

from detector import is_lying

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

signal_buffers = create_signal_buffers(REGIONS)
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

def extract_signal(frame, roi):
    x, y, w, h = roi
    patch = frame[y:y+h, x:x+w]
    if patch.size == 0:
        return None
    return np.mean(patch[:, :, 1])  # green channel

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
                signal = extract_signal(frame, roi)
                if signal is not None:
                    update_signal_buffer(signal_buffers, region, signal)
                rx, ry, rw, rh = roi
                cv2.rectangle(frame, (rx,ry), (rx+rw, ry+rh), (255,0,0), 1)

            time_buffer.append(current_time)
            break  # only first face

        # -----------------------------
        # HEART RATE COMPUTATION
        # -----------------------------
        final_bpm = compute_final_bpm(signal_buffers, time_buffer, REGIONS, heart_rate_readings)

        # -----------------------------
        # DISPLAY INFO
        # -----------------------------
        count += 1
        cv2.putText(frame, f"Frame Count: {count}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (30,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        if final_bpm is not None:
            cv2.putText(frame, f"Heart Rate: {int(final_bpm)} BPM", (30,130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Multi-Region rPPG", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    stream.stop()
    stream.close()
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
    cap.release()
    cv2.destroyAllWindows()