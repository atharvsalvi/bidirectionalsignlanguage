import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pickle
import pandas as pd

# Load model
try:
    model_dict = pickle.load(open('models/model.p', 'rb'))
    model = model_dict['model']
except FileNotFoundError:
    print("Error: Model file 'models/model.p' not found. Please run 'train_classifier.py' first.")
    exit()

# Initialize MediaPipe HandLandmarker
try:
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options,
                                           num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)
except Exception as e:
    print(f"Error initializing MediaPipe: {e}")
    print("Make sure 'hand_landmarker.task' is present in the directory.")
    exit()

cap = cv.VideoCapture(0)

while True:

    data_temp = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break
        
    H, W, _ = frame.shape

    imgRGB = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    
    # Create MP Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
    
    detection_result = detector.detect(mp_image)
    
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            data_temp = [] # Reset for each hand
            x_ = []
            y_ = []
            
            x_max = 0
            y_max = 0
            x_min = 1
            y_min = 1
            
            for lm in hand_landmarks:
                x, y = lm.x, lm.y
                x_.append(x)
                y_.append(y)
                x_max = max(x, x_max)
                y_max = max(y, y_max)
                x_min = min(x, x_min)
                y_min = min(y, y_min)

            for lm in hand_landmarks:
                x, y = lm.x, lm.y
                # Normalization
                if x_max - x_min == 0:
                    norm_x = 0
                else:
                    norm_x = (x - x_min) / (x_max - x_min)
                    
                if y_max - y_min == 0:
                    norm_y = 0
                else:
                    norm_y = (y - y_min) / (y_max - y_min)
                
                data_temp.append(norm_x)
                data_temp.append(norm_y)

            # Predict
            try:
                # Ensure input shape is (1, n_features)
                input_data = np.asarray([data_temp])
                prediction = model.predict(input_data)
                
                # Check if prediction is numeric or string
                pred_val = prediction[0]
                # If model predicts string directly (e.g. '0'), convert to int for dictionary lookup
                try:
                    idx = int(pred_val)
                    if idx in labels_dict:
                        predicted_character = labels_dict[idx]
                    else:
                        predicted_character = str(pred_val)
                except (ValueError, KeyError):
                    predicted_character = str(pred_val)
                    
            except Exception as e:
                with open("error_log.txt", "a") as f:
                    f.write(f"Error: {e}\nShape: {np.asarray([data_temp]).shape}\n")
                predicted_character = "Error"

            # Draw bounding box (convert normalized coordinates back to pixel coordinates for display)
            x1 = int(min(x_) * W)
            y1 = int(min(y_) * H)
            x2 = int(max(x_) * W)
            y2 = int(max(y_) * H)

            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv.putText(frame, predicted_character, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                       cv.LINE_AA)

    cv.imshow('frame', frame)
    if cv.waitKey(25) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()