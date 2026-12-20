import cv2 
import numpy as np
import os
from collections import deque
from tensorflow.keras.models import load_model
import winsound




# Load trained model

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "drowsiness_model.h5"

model = load_model(MODEL_PATH)

# Haar cascades
facecascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyecascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Webcam setup
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)


# Prediction smoothing
recent_preds = deque(maxlen=10)
ct = 0

counter = 0

while True:
    success, img = cap.read()
    if not success:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = facecascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w] 
        eyes = eyecascade.detectMultiScale(face_roi)

        if len(eyes) > 0:
            (ex, ey, ew, eh) = eyes[0]  # Take only first eye
            eye_crop = face_roi[ey:ey+eh, ex:ex+ew]

            try:
                eye_crop = cv2.resize(eye_crop, (128, 128))
                eye_crop_color = cv2.cvtColor(eye_crop, cv2.COLOR_GRAY2RGB)
                eye_crop_norm = eye_crop_color.astype('float32')
                eye_input = np.expand_dims(eye_crop_norm, axis=0)

                yp = model.predict(eye_input, verbose=0)[0][0]
                recent_preds.append(yp)

                
                # Show the eye crop on screen
                cv2.imshow("Eye Crop", eye_crop_color)

                # Count drowsy frames
                print(np.mean(recent_preds))
                if len(recent_preds) == 10 and np.mean(recent_preds) < 0.56:
                    ct += 1
                    recent_preds.clear()

            except Exception as e:
                print("[ERROR] Preprocessing issue:", e)

    # Drowsiness warning
    if ct >= 3:
        winsound.Beep(frequency=1000, duration=1500)
        print("😴 DROWSINESS DETECTED!")
        cv2.putText(img, "DROWSY!!!!", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        ct = 0

    # Show the annotated frame
    cv2.imshow("Video Feed", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
         
    
cap.release()
cv2.destroyAllWindows()
