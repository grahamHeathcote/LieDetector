import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# Define a region of interest (ROI) around the chest
x, y, w, h = 200, 150, 200, 200  # adjust based on camera and person

prev_frame = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    roi = frame[y:y+h, x:x+w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if prev_frame is None:
        prev_frame = gray
        continue

    # Compute difference between frames
    diff = cv2.absdiff(prev_frame, gray)
    motion = np.sum(diff)

    if motion > 100000:  # threshold to detect movement
        print("Breathing detected")
    else:
        print("No significant movement")

    prev_frame = gray

    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.imshow("Breathing Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()