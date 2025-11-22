import os
import cv2 as cv
import matplotlib.pyplot as plt
import mediapipe as mp
import pandas as pd

data = "./images/"

mpHands = mp.solutions.hands
hands = mpHands.Hands(static_image_mode=True)
mpDraw = mp.solutions.drawing_utils

points_data = []
points_label = []

for dir in os.listdir(data):
    for img_path in os.listdir(os.path.join(data, dir)):

        data_temp = []

        img = cv.imread(os.path.join(data, dir, img_path))

        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        results = hands.process(imgRGB)
        if(results.multi_hand_landmarks):
            for h in results.multi_hand_landmarks:
                for i in h.landmark:
                    data_temp.append(i.x)
                    data_temp.append(i.y)

                break

            points_data.append(data_temp)
            points_label.append(dir)

df = pd.DataFrame(points_data)

df.insert(0, 'label', points_label)

output_csv_path = 'sign_language_landmarks.csv'
df.to_csv(output_csv_path, index=False)

