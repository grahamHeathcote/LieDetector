import cv2

# Open default camera (0 = first webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

while True:
    # Capture frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Show the frame
    cv2.imshow("Camera Stream", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()