import cv2
from ultralytics import YOLO
import pyttsx3
import threading

# Initialize pyttsx3 engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Speed of speech

# Load YOLOv11n model
model = YOLO("./models/yolo11n.pt")  # Ensure this path is correct

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

# Function to speak in a separate thread
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print("Speech error:", e)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_height, img_width = frame.shape[:2]
    results = model(frame)
    annotated_frame = results[0].plot()

    # Announce all detected objects with confidence > 0.7 immediately
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            if confidence < 0.6:
                continue  # Skip low-confidence detections

            class_name = model.names[cls_id]

            # Determine horizontal position
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            center_x = (x1 + x2) / 2
            if center_x < img_width / 3:
                position = "on your right"
            elif center_x > 2 * img_width / 3:
                position = "on your left"
            else:
                position = "in front of you"

            speech_text = f"{class_name} detected {position}"
            threading.Thread(target=speak, args=(speech_text,), daemon=True).start()

    cv2.imshow("YOLOv11n Real-Time Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
engine.stop()
