from ultralytics import YOLO
import cv2
import math

# start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# model
model = YOLO(r"C:/Users/Win10/3D Objects/best_float32.tflite")

# object classes
classNames = ["Platelets","RBC","WBC"]

# Create Full-Screen Window
cv2.namedWindow("Webcam", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Webcam", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    results = model(img, stream=True)

    # coordinates
    for r in results:
        boxes = r.boxes

        for box in boxes:
            # bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 3)

            # confidence
            confidence = math.ceil((box.conf[0] * 100)) / 100

            # class name
            cls = int(box.cls[0])

            # if cls < len(classNames):
            #     cv2.putText(img, classNames[cls], (x1, y1),
            #     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            #label
            cv2.putText(img, classNames[cls], (x1, y1),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Webcam", img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()