import os
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd

data = "./images/"

# Create an HandLandmarker object.
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

points_data = []
points_label = []

for dir in os.listdir(data):
    if not os.path.isdir(os.path.join(data, dir)):
        continue
    for img_path in os.listdir(os.path.join(data, dir)):
        
        data_temp = []
        
        img_full_path = os.path.join(data, dir, img_path)
        img = cv.imread(img_full_path)
        if img is None:
            continue

        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        
        # Create MP Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
        
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            for h in detection_result.hand_landmarks:
                # bounding box calculation
                x_max = 0
                y_max = 0
                x_min = 1
                y_min = 1
                for lm in h:
                    x, y = lm.x, lm.y
                    x_max = max(x, x_max)
                    y_max = max(y, y_max)
                    x_min = min(x, x_min)
                    y_min = min(y, y_min)

                for lm in h:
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

                break

            points_data.append(data_temp)
            points_label.append(dir)

df = pd.DataFrame(points_data)

# Add labels
df.insert(0, 'label', points_label)

output_csv_path = 'sign_language_landmarks.csv'
df.to_csv(output_csv_path, index=False)

