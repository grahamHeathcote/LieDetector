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
# SIGNAL EXTRACTION FOR HR + SpO2
# -----------------------------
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
    """
    Estimate SpO2 using the ratio-of-ratios method.
    red_signal & green_signal: numpy arrays of same length (pulsatile)
    Returns: approximate SpO2 in %
    """
    red_signal = np.array(red_signal)
    green_signal = np.array(green_signal)
    if len(red_signal) < 2 or len(green_signal) < 2:
        return None

    # Remove DC (mean) component
    red_ac = red_signal - np.mean(red_signal)
    green_ac = green_signal - np.mean(green_signal)
    
    # AC/DC ratio
    red_ratio = np.std(red_ac) / np.mean(red_signal)
    green_ratio = np.std(green_ac) / np.mean(green_signal)

    # Ratio-of-ratios
    if green_ratio == 0:
        return None
    R = red_ratio / green_ratio

    # Empirical calibration formula (typical for camera PPG)
    spo2 = 110 - 25 * R
    return np.clip(spo2, 70, 100)  # realistic range

# -----------------------------
# COMPUTE SpO2 OVER REGIONS
# -----------------------------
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
def update_signal_buffers(signal_buffers, region, green_val):
    signal_buffers[region].append(green_val)

def create_signal_buffers(regions):
    return {r: deque(maxlen=BUFFER_SIZE) for r in regions}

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
