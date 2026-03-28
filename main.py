import cv2
import numpy as np
from scipy.signal import butter, lfilter
from collections import deque
import time
import sounddevice as sd
from scipy.io.wavfile import write
import sys
import select
import termios
import tty

## AUDIO
SAMPLE_RATE = 44100
recording = False
frames = []

# Store terminal settings so we can restore them later
old_settings = termios.tcgetattr(sys.stdin)

# -----------------------------
# PARAMETERS
# -----------------------------
BUFFER_SIZE = 300
MIN_HZ = 0.7
MAX_HZ = 3.0
FPS_SMOOTHING = 0.9

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek",
    "nose_bridge",
    # "chin"
]

# buffers per region
signal_buffers = {r: deque(maxlen=BUFFER_SIZE) for r in REGIONS}
time_buffer = deque(maxlen=BUFFER_SIZE)

heart_rate_readings = deque(maxlen=30)

# face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

fps = 30
last_time = time.time()

# -----------------------------
# FILTER
# -----------------------------
def bandpass_filter(data, low, high, fs, order=3):

    nyquist = 0.5 * fs
    low /= nyquist
    high /= nyquist

    b, a = butter(order, [low, high], btype="band")

    return lfilter(b, a, data)

# -----------------------------
# HEART RATE ESTIMATION
# -----------------------------
def estimate_heart_rate(signal, fs):

    signal = np.array(signal)

    signal = signal - np.mean(signal)

    filtered = bandpass_filter(signal, MIN_HZ, MAX_HZ, fs)

    fft = np.fft.rfft(filtered)
    freqs = np.fft.rfftfreq(len(filtered), d=1/fs)

    valid = np.where((freqs >= MIN_HZ) & (freqs <= MAX_HZ))

    fft = np.abs(fft[valid])
    freqs = freqs[valid]

    if len(fft) == 0:
        return None

    peak = np.argmax(fft)

    return freqs[peak] * 60

# -----------------------------
# ROI DEFINITIONS
# -----------------------------
def get_rois(frame, face):

    x, y, w, h = face

    rois = {}

    rois["forehead"] = (
        x + int(w*0.3),
        y + int(h*0.05),
        int(w*0.4),
        int(h*0.15)
    )

    rois["left_cheek"] = (
        x + int(w*0.2),
        y + int(h*0.5),
        int(w*0.15),
        int(h*0.125)
    )

    rois["right_cheek"] = (
        x + int(w*0.65),
        y + int(h*0.5),
        int(w*0.15),
        int(h*0.125)
    )

    rois["nose_bridge"] = (
        x + int(w*0.4625),
        y + int(h*0.4),
        int(w*0.075),
        int(h*0.15)
    )

    # rois["chin"] = (
    #     x + int(w*0.4),
    #     y + int(h*0.85),
    #     int(w*0.2),
    #     int(h*0.1)
    # )

    return rois

# -----------------------------
# SIGNAL EXTRACTION
# -----------------------------
def extract_signal(frame, roi):

    x, y, w, h = roi

    patch = frame[y:y+h, x:x+w]

    if patch.size == 0:
        return None

    green = patch[:, :, 1]

    return np.mean(green)

def callback(indata, frame_count, time_info, status):
    global frames
    if recording:
        frames.append(indata.copy())

def key_pressed():
    """Check if a key was pressed without blocking."""
    return select.select([sys.stdin], [], [], 0)[0]

# -----------------------------
# MAIN LOOP
# -----------------------------
count = 0
tty.setcbreak(sys.stdin.fileno())

stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    callback=callback
)

stream.start()

print("Press 'a' to start recording")
print("Press 's' to stop recording and save recording.wav")
print("Press 'q' to quit")

try:
    while True:

        
        if key_pressed():
            key = sys.stdin.read(1)

            if key == "a" and not recording:
                frames = []
                recording = True
                print("Recording started...")

            elif key == "s" and recording:
                recording = False
                print("Recording stopped. Saving file...")

                if len(frames) > 0:
                    audio = np.concatenate(frames, axis=0)
                    write("recording.wav", SAMPLE_RATE, audio)
                    print("Saved as recording.wav")
                else:
                    print("No audio captured.")

            elif key == "q":
                print("Exiting...")
                break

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

        bpm_estimates = []

        for face in faces:

            rois = get_rois(frame, face)

            x,y,w,h = face

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            for region, roi in rois.items():

                signal = extract_signal(frame, roi)

                if signal is None:
                    continue

                signal_buffers[region].append(signal)

                rx, ry, rw, rh = roi

                cv2.rectangle(frame,(rx,ry),(rx+rw,ry+rh),(255,0,0),1)

            time_buffer.append(current_time)

            break

        # -----------------------------
        # HEART RATE COMPUTATION
        # -----------------------------
        if len(time_buffer) == BUFFER_SIZE:

            duration = time_buffer[-1] - time_buffer[0]

            if duration > 0:

                fs = BUFFER_SIZE / duration

                for region in REGIONS:

                    if len(signal_buffers[region]) == BUFFER_SIZE:

                        bpm = estimate_heart_rate(signal_buffers[region], fs)

                        if bpm is not None:
                            bpm_estimates.append(bpm)

        # combine results
        final_bpm = None

        if len(bpm_estimates) > 0:
            buffer_bpms = np.median(bpm_estimates)
            heart_rate_readings.append(buffer_bpms)
            final_bpm = np.mean(heart_rate_readings)

        count += 1
        cv2.putText(
            frame, 
            f"Frame Count: {count}",
            (30,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2
        )
        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (30,90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2
        )

        # -----------------------------
        # DISPLAY
        # -----------------------------
        if final_bpm is not None:

            cv2.putText(
                frame,
                f"Heart Rate: {int(final_bpm)} BPM",
                (30,130),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

        cv2.imshow("Multi-Region rPPG", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    stream.stop()
    stream.close()
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

cap.release()
cv2.destroyAllWindows()