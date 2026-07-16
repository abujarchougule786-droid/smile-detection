import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

smile_cascade = cv2.CascadeClassifier(
    "haarcascade_smile.xml"
)

cap = cv2.VideoCapture(0)

data = []

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    smile_count = 0

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        smiles = smile_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.7,
            minNeighbors=20
        )

        smile_count = len(smiles)

        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(
                roi_color,
                (sx, sy),
                (sx + sw, sy + sh),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Smile Detected 😊",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        if smile_count > 0:
            data.append({
                "Date": datetime.now().strftime("%Y-%m-%d"),
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Smiles": smile_count
            })

    cv2.imshow("Smile Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save CSV
if len(data) > 0:
    df = pd.DataFrame(data)

    if os.path.exists("smile_data.csv"):
        old = pd.read_csv("smile_data.csv")
        df = pd.concat([old, df])

    df.to_csv("smile_data.csv", index=False)

    print("Face Loaded:", not face_cascade.empty())
    print("Smile Loaded:", not smile_cascade.empty())

    print("CSV Saved Successfully!")