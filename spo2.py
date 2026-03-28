
import numpy as np

from consts import (
    BUFFER_SIZE
)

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
    spo2 = 112 - 20 * R
    return np.clip(spo2, 80, 100)

def update_spo2_buffers(signal_buffers, region, red_val, green_val):
    signal_buffers[region]["red"].append(red_val)
    signal_buffers[region]["green"].append(green_val)

def compute_final_spo2(signal_buffers, regions, spo2_readings):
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
    
    final_spo2 = np.mean(spo2_estimates)
    spo2_readings.append(final_spo2)
    return np.mean(spo2_readings)