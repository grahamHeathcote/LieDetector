import whisper
import re

# Load model (tiny, base, small, medium, large)
model = whisper.load_model("base")

# Transcribe audio file
result = model.transcribe("./audio_tests.wav")

segments = result["segments"]

for seg in segments:
    print(seg["start"], seg["end"], seg["text"])


FILLERS = {"um", "uh", "erm", "ah"}
HEDGES = {"maybe", "i think", "sort of", "kind of", "probably"}

def hesitation_score(text):
    text_lower = text.lower()

    words = text_lower.split()
    total_words = len(words) if words else 1

    filler_count = sum(1 for w in words if w in FILLERS)
    hedge_count = sum(1 for h in HEDGES if h in text_lower)

    # simple repetition detection
    repetition = len(re.findall(r"\b(\w+)\s+\1\b", text_lower))

    score = (
        0.4 * (filler_count / total_words) +
        0.4 * (hedge_count / total_words) +
        0.2 * repetition
    )

    return min(score * 5, 1.0)  # normalize

def pause_score(prev_seg, curr_seg):
    gap = curr_seg["start"] - prev_seg["end"]

    # normalize: >1.5s = suspicious pause
    return min(gap / 1.5, 1.0)

import librosa
import numpy as np

y, sr = librosa.load("./audio_tests.wav", sr=None)

def stress_score(y_segment, sr):
    # pitch
    pitches, magnitudes = librosa.piptrack(y=y_segment, sr=sr)
    pitch_vals = pitches[pitches > 0]

    pitch_var = np.var(pitch_vals) if len(pitch_vals) else 0

    # energy
    energy = librosa.feature.rms(y=y_segment)[0]
    energy_var = np.var(energy)

    # normalize (you’ll tune these)
    score = 0.5 * pitch_var + 0.5 * energy_var

    return min(score * 10, 1.0)

def get_audio_segment(y, sr, start, end):
    return y[int(start * sr):int(end * sr)]

UNCERTAINTY_WORDS = {
    "maybe", "probably", "possibly", "i guess", "i think", "not sure"
}

def uncertainty_score(text):
    text_lower = text.lower()

    count = sum(1 for w in UNCERTAINTY_WORDS if w in text_lower)

    return min(count / 3, 1.0)


def suspicion_score(stress, hesitation, uncertainty):
    return (
        0.4 * stress +
        0.4 * hesitation +
        0.2 * uncertainty
    )


def generate_data(path: str):
    results = []

    for i, seg in enumerate(segments):
        text = seg["text"]

        # TEXT FEATURES
        h_text = hesitation_score(text)
        u_score = uncertainty_score(text)

        # PAUSE FEATURE
        if i > 0:
            h_pause = pause_score(segments[i-1], seg)
        else:
            h_pause = 0

        hesitation = min(h_text + h_pause, 1.0)

        # AUDIO FEATURES
        y_seg = get_audio_segment(y, sr, seg["start"], seg["end"])
        stress = stress_score(y_seg, sr)

        # FINAL
        suspicion = suspicion_score(stress, hesitation, u_score)

        results.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": text,
            "stress": stress,
            "hesitation": hesitation,
            "uncertainty": u_score,
            "suspicion": suspicion
        })

    print(results)