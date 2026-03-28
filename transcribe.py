import whisper

# Load model (tiny, base, small, medium, large)
model = whisper.load_model("base")

# Transcribe audio file
result = model.transcribe("../audio_tests.wav")

# Print result
print(result["text"])
