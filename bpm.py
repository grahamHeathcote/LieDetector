import numpy as np
from scipy.signal import butter, filtfilt, detrend
from collections import deque

from consts import (
    BUFFER_SIZE,
    MAX_HZ,
    MIN_HZ
)

# -----------------------------
# BANDPASS FILTER
# -----------------------------
def bandpass_filter(data, low, high, fs, order=3):
    nyquist = 0.5 * fs
    low /= nyquist
    high /= nyquist

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data)  # zero-phase filtering


# -----------------------------
# SIGNAL EXTRACTION (ROI)
# -----------------------------
def extract_signals(frame, roi):
    x, y, w, h = roi
    patch = frame[y:y+h, x:x+w]

    if patch.size == 0:
        return None, None

    red_mean = np.mean(patch[:, :, 2])
    green_mean = np.mean(patch[:, :, 1])

    detrended_red = detrend(red_mean)
    detrended_green = detrend(green_mean)

    red_normal = detrended_red / np.linalg.norm(detrended_red) if np.linalg.norm(detrended_red) != 0 else 0
    green_normal = detrended_green / np.linalg.norm(detrended_green) if np.linalg.norm(detrended_green) != 0 else 0

    return red_normal, green_normal


# -----------------------------
# FFT PEAK INTERPOLATION
# improves frequency resolution
# -----------------------------
def interpolate_peak(freqs, spectrum, peak_index):
    if peak_index <= 0 or peak_index >= len(spectrum) - 1:
        return freqs[peak_index]

    alpha = spectrum[peak_index - 1]
    beta = spectrum[peak_index]
    gamma = spectrum[peak_index + 1]

    denom = alpha - 2 * beta + gamma
    if denom == 0:
        return freqs[peak_index]

    correction = 0.5 * (alpha - gamma) / denom
    bin_width = freqs[1] - freqs[0]

    return freqs[peak_index] + correction * bin_width


# -----------------------------
# HEART RATE ESTIMATION
# -----------------------------
def estimate_heart_rate(signal, fs):

    signal = np.array(signal)

    if len(signal) < 10:
        return None

    # remove slow trends
    signal = detrend(signal)

    # normalize amplitude
    std = np.std(signal)
    if std == 0:
        return None
    signal = signal / std

    # bandpass filter
    filtered = bandpass_filter(signal, MIN_HZ, MAX_HZ, fs)

    # windowing (reduces spectral leakage)
    window = np.hamming(len(filtered))
    filtered = filtered * window

    # FFT
    fft = np.fft.rfft(filtered)
    spectrum = np.abs(fft)

    freqs = np.fft.rfftfreq(len(filtered), d=1/fs)

    # keep valid HR frequencies
    valid = np.where((freqs >= MIN_HZ) & (freqs <= MAX_HZ))

    if len(valid[0]) == 0:
        return None

    spectrum = spectrum[valid]
    freqs = freqs[valid]

    if len(spectrum) == 0:
        return None

    peak = np.argmax(spectrum)

    peak_freq = interpolate_peak(freqs, spectrum, peak)

    bpm = peak_freq * 60.0

    return bpm


# -----------------------------
# ROI SIGNAL BUFFER MANAGEMENT
# -----------------------------
def update_signal_buffers(signal_buffers, region, green_val):
    signal_buffers[region].append(green_val)


def create_signal_buffers(regions):
    return {r: deque(maxlen=BUFFER_SIZE) for r in regions}


# -----------------------------
# FINAL BPM COMPUTATION
# -----------------------------
def compute_final_bpm(signal_buffers, time_buffer, regions, heart_rate_readings):

    if len(time_buffer) < BUFFER_SIZE:
        return None

    duration = time_buffer[-1] - time_buffer[0]

    if duration <= 0:
        return None

    # safer sampling rate estimate
    fs = (len(time_buffer) - 1) / duration

    bpm_estimates = []

    for region in regions:

        if len(signal_buffers[region]) == BUFFER_SIZE:

            bpm = estimate_heart_rate(signal_buffers[region], fs)

            if bpm is not None:
                bpm_estimates.append(bpm)

    if len(bpm_estimates) == 0:
        return None

    # combine regions robustly
    buffer_bpm = np.median(bpm_estimates)

    heart_rate_readings.append(buffer_bpm)

    # smooth output but avoid long lag
    recent = list(heart_rate_readings)[-5:]

    return float(np.median(recent))