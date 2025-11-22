import cv2 as cv
import os
import mediapipe as mp
import numpy as np
import pickle
import pandas as pd

model = pickle.load(open('models/RandomForestClassifier.pkl', 'rb'))

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

try:
    EXPECTED_FEATURE_NAMES = model.feature_names_in_
except AttributeError:
    EXPECTED_FEATURE_NAMES = None

cap = cv.VideoCapture(0)

model_dict = {0: 'A', 1: 'B', 2: 'L'}

while True:

    data_temp = []
    
    success, img = cap.read()
    imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if(results.multi_hand_landmarks):
        for h in results.multi_hand_landmarks:
            for i in h.landmark:
               mpDraw.draw_landmarks(img, h, mpHands.HAND_CONNECTIONS)

        for h in results.multi_hand_landmarks:
            for i in h.landmark:
                data_temp.append(i.x)
                data_temp.append(i.y)

        if EXPECTED_FEATURE_NAMES is not None and len(data_temp) == len(EXPECTED_FEATURE_NAMES):
                
            data_df = pd.DataFrame([data_temp], columns=EXPECTED_FEATURE_NAMES)
            prediction = model.predict(data_df)
            
            print(prediction[0])
        
            cv.putText(img, str(model_dict[prediction[0]]), (50, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
               
    cv.imshow('cam', img)
    cv.waitKey(25)

cap.release()
cv.destroyAllWindows()