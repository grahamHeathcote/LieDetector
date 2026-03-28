# transcribe.py
import whisper
import re
import librosa
import numpy as np

FILLERS = {"um", "uh", "erm", "ah"}
HEDGES = {"maybe", "i think", "sort of", "kind of", "probably"}
UNCERTAINTY_WORDS = {"maybe", "probably", "possibly", "i guess", "i think", "not sure"}

# Load model once
model = whisper.load_model("base")

def hesitation_score(text):
    text_lower = text.lower()
    words = text_lower.split()
    total_words = len(words) if words else 1
    filler_count = sum(1 for w in words if w in FILLERS)
    hedge_count = sum(1 for h in HEDGES if h in text_lower)
    repetition = len(re.findall(r"\b(\w+)\s+\1\b", text_lower))
    score = 0.4*(filler_count/total_words) + 0.4*(hedge_count/total_words) + 0.2*repetition
    return min(score*5, 1.0)

def pause_score(prev_seg, curr_seg):
    gap = curr_seg["start"] - prev_seg["end"]
    return min(gap/1.5, 1.0)

def stress_score(y_segment, sr):
    pitches, magnitudes = librosa.piptrack(y=y_segment, sr=sr)
    pitch_vals = pitches[pitches > 0]
    pitch_var = np.var(pitch_vals) if len(pitch_vals) else 0
    energy = librosa.feature.rms(y=y_segment)[0]
    energy_var = np.var(energy)
    score = 0.5*pitch_var + 0.5*energy_var
    return min(score*10, 1.0)

def get_audio_segment(y, sr, start, end):
    return y[int(start*sr):int(end*sr)]

def uncertainty_score(text):
    text_lower = text.lower()
    count = sum(1 for w in UNCERTAINTY_WORDS if w in text_lower)
    return min(count/3, 1.0)

def suspicion_score(stress, hesitation, uncertainty):
    return 0.4*stress + 0.4*hesitation + 0.2*uncertainty

def process_audio_file(path: str):
    print("Processing...")
    y, sr = librosa.load(path, sr=None)
    result = model.transcribe(path)
    segments = result["segments"]
    results = []

    for i, seg in enumerate(segments):
        text = seg["text"]
        h_text = hesitation_score(text)
        u_score = uncertainty_score(text)
        h_pause = pause_score(segments[i-1], seg) if i > 0 else 0
        hesitation = min(h_text + h_pause, 1.0)
        y_seg = get_audio_segment(y, sr, seg["start"], seg["end"])
        stress = stress_score(y_seg, sr)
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

    for r in results:
        print(r)
    return results