import numpy as np
from scipy.signal import butter, lfilter
from collections import deque

# -----------------------------
# PARAMETERS
# -----------------------------
BUFFER_SIZE = 300
MIN_HZ = 0.7
MAX_HZ = 3.0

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
    signal -= np.mean(signal)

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
# ROI SIGNAL BUFFER MANAGEMENT
# -----------------------------
def create_signal_buffers(regions):
    return {r: deque(maxlen=BUFFER_SIZE) for r in regions}

def update_signal_buffer(signal_buffers, region, value):
    signal_buffers[region].append(value)

def compute_final_bpm(signal_buffers, time_buffer, regions, heart_rate_readings):
    if len(time_buffer) < BUFFER_SIZE:
        return None

    duration = time_buffer[-1] - time_buffer[0]
    if duration <= 0:
        return None

    fs = BUFFER_SIZE / duration
    bpm_estimates = []

    for region in regions:
        if len(signal_buffers[region]) == BUFFER_SIZE:
            bpm = estimate_heart_rate(signal_buffers[region], fs)
            if bpm is not None:
                bpm_estimates.append(bpm)

    if len(bpm_estimates) == 0:
        return None

    buffer_bpms = np.median(bpm_estimates)
    heart_rate_readings.append(buffer_bpms)
    return np.mean(heart_rate_readings)
