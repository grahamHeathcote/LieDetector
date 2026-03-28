import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import sys
import select
import termios
import tty
import time

samplerate = 44100
recording = False
frames = []

# Store terminal settings so we can restore them later
old_settings = termios.tcgetattr(sys.stdin)

def callback(indata, frame_count, time_info, status):
    global frames
    if recording:
        frames.append(indata.copy())

def key_pressed():
    """Check if a key was pressed without blocking."""
    return select.select([sys.stdin], [], [], 0)[0]

try:
    tty.setcbreak(sys.stdin.fileno())

    stream = sd.InputStream(
        samplerate=samplerate,
        channels=1,
        callback=callback
    )

    stream.start()

    print("Press 'a' to start recording")
    print("Press 's' to stop recording and save recording.wav")
    print("Press 'q' to quit")

    while True:

        # -------------------------
        # NON-BLOCKING KEY CHECK
        # -------------------------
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
                    write("recording.wav", samplerate, audio)
                    print("Saved as recording.wav")
                else:
                    print("No audio captured.")

            elif key == "q":
                print("Exiting...")
                break

        time.sleep(0.01)

finally:
    stream.stop()
    stream.close()
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)