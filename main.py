import cv2
import numpy as np
from collections import deque
import time

from bpm import (
    create_signal_buffers as create_hr_buffers,
    update_signal_buffers as update_hr_buffers,
    compute_final_bpm,
)

from spo2 import (
    compute_final_spo2,
    update_spo2_buffers
)

from predict import (
    predict_emotion_from_frame
)

from consts import (
    BUFFER_SIZE,
    MAX_HZ,
    MIN_HZ
)

FPS_SMOOTHING = 0.9
REGIONS = ["forehead", "left_cheek", "right_cheek"]

# -----------------------------
# FACE STORAGE
# -----------------------------
faces_data = {}
face_embeddings = {}
next_face_id = 0

FACE_MATCH_THRESHOLD = 0.30
FACE_TIMEOUT = 10.0


def create_face_data(face):
    return {
        "hr_buffers": create_hr_buffers(REGIONS),
        "spo2_buffers": {r: {"red": deque(maxlen=BUFFER_SIZE), "green": deque(maxlen=BUFFER_SIZE)} for r in REGIONS},
        "time_buffer": deque(maxlen=BUFFER_SIZE),
        "hr_readings": deque(maxlen=30),
        "spo2_readings": deque(maxlen=30),
        "last_position": list(face),
        "last_seen": time.time()
    }

# -----------------------------
# FACE DETECTOR
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -----------------------------
# OPENCV FACE RECOGNIZER
# -----------------------------
recognizer = cv2.FaceRecognizerSF.create(
    "./face_recognition_sface_2021dec.onnx",
    ""
)

cap = cv2.VideoCapture(0)

fps = 30
last_time = time.time()


# -----------------------------
# FACE MATCHING
# -----------------------------
def match_faces(frame, detected_faces):

    global next_face_id

    tracked = []
    ids_found = []

    # If the number of detected faces decreased, use embeddings
    use_embeddings = len(detected_faces) <= len(faces_data)

    if use_embeddings:
        centers = [((x + w//2), (y + h//2)) for (x, y, w, h) in detected_faces]
        
        # Match by closest center
        existing_ids = list(faces_data.keys())
        existing_centers = [
            (
                faces_data[fid].get("last_position", (0,0))[0] + faces_data[fid].get("last_position", (0,0))[2]//2,
                faces_data[fid].get("last_position", (0,0))[1] + faces_data[fid].get("last_position", (0,0))[3]//2
            )
            for fid in existing_ids
        ]

        for i, (x, y, w, h) in enumerate(detected_faces):
            cx, cy = centers[i]

            if existing_centers:
                # find closest previous face
                distances = [np.linalg.norm(np.array([cx, cy]) - np.array(ec)) for ec in existing_centers]
                min_idx = np.argmin(distances)
                fid = existing_ids[min_idx]

                # Remove matched to prevent duplicates
                existing_ids.pop(min_idx)
                existing_centers.pop(min_idx)
            else:
                # new face
                fid = next_face_id
                next_face_id += 1
                faces_data[fid] = create_face_data((x, y, w, h))
                print("new face")

            tracked.append((fid, (x, y, w, h)))
            ids_found.append(fid)
            faces_data[fid]["last_position"] = (x, y, w, h)
    else:
        for (x, y, w, h) in detected_faces:

            face_box = np.array([x, y, w, h])

            aligned_face = recognizer.alignCrop(frame, face_box)

            if aligned_face is None:
                continue

            embedding = recognizer.feature(aligned_face).flatten()

            best_id = None
            best_score = -1

            for fid, stored_embedding in face_embeddings.items():
                if fid in ids_found:
                    continue

                score = np.dot(embedding, stored_embedding) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_embedding)
                )

                if score > best_score:
                    best_score = score
                    best_id = fid

            if best_id is None or best_score < FACE_MATCH_THRESHOLD:

                best_id = next_face_id
                next_face_id += 1

                face_embeddings[best_id] = embedding.copy()
                faces_data[best_id] = create_face_data((x, y, w, h))

            tracked.append((best_id, (x, y, w, h)))
            ids_found.append(best_id)

    return tracked


# -----------------------------
# ROI FUNCTIONS
# -----------------------------
def get_rois(frame, face):
    x, y, w, h = face
    return {
        "forehead": (x + int(w*0.3), y + int(h*0.05), int(w*0.4), int(h*0.15)),
        "left_cheek": (x + int(w*0.2), y + int(h*0.5), int(w*0.15), int(h*0.125)),
        "right_cheek": (x + int(w*0.65), y + int(h*0.5), int(w*0.15), int(h*0.125))
    }


def extract_signals(frame, roi):

    x, y, w, h = roi

    patch = frame[y:y+h, x:x+w]

    if patch.size == 0:
        return None, None

    red_mean = np.mean(patch[:, :, 2])
    green_mean = np.mean(patch[:, :, 1])

    return red_mean, green_mean


# -----------------------------
# MAIN LOOP
# -----------------------------
count = 0

try:

    while True:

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

        # remove stale faces
        for fid in list(faces_data.keys()):

            if current_time - faces_data[fid]["last_seen"] > FACE_TIMEOUT:

                del faces_data[fid]

                if fid in face_embeddings:
                    del face_embeddings[fid]

        # -----------------------------
        # MATCH FACES
        # -----------------------------
        tracked_faces = match_faces(frame, faces)

        # -----------------------------
        # PROCESS EACH FACE
        # -----------------------------
        for face_id, face in tracked_faces:

            x, y, w, h = face

            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

            face_store = faces_data[face_id]

            rois = get_rois(frame, face)

            for region, roi in rois.items():

                red_signal, green_signal = extract_signals(frame, roi)

                if red_signal is not None and green_signal is not None:

                    update_hr_buffers(
                        face_store["hr_buffers"],
                        region,
                        green_signal
                    )

                    update_spo2_buffers(
                        face_store["spo2_buffers"],
                        region,
                        red_signal,
                        green_signal
                    )

                rx, ry, rw, rh = roi

                cv2.rectangle(frame, (rx,ry), (rx+rw, ry+rh), (255,0,0), 1)

            face_store["time_buffer"].append(current_time)
            faces_data[face_id]["last_seen"] = current_time

            # -----------------------------
            # COMPUTE SIGNALS
            # -----------------------------
            final_bpm = compute_final_bpm(
                face_store["hr_buffers"],
                face_store["time_buffer"],
                REGIONS,
                face_store["hr_readings"]
            )

            final_spo2 = compute_final_spo2(
                face_store["spo2_buffers"],
                REGIONS,
                face_store["spo2_readings"]
            )

            text_y = y - 10

            if final_bpm is not None:

                cv2.putText(
                    frame,
                    f"HR: {int(final_bpm)} BPM",
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

                text_y -= 20

            # Pick the face out the frame
            face_clip = frame[y:y+h, x:x+w]
            emotion = predict_emotion_from_frame(face_clip)

            if final_spo2 is not None:

                cv2.putText(
                    frame,
                    f"SpO2: {int(final_spo2)}%",
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,0,255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Emotion: {emotion}",
                    (x, y + h + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"ID: {face_id}",
                (x, y + h + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        count += 1

        cv2.putText(frame, f"Frame Count: {count}", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (30,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("Multi-Face rPPG + SpO2", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()