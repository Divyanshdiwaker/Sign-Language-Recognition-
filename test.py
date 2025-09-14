import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os
from cvzone.ClassificationModule import Classifier


cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
classifier = Classifier(
    r"C:\Users\91997\Desktop\Project\Project X\converted_keras\keras_model.h5",
    r"C:\Users\91997\Desktop\Project\Project X\converted_keras\labels.txt"
)


offset = 20
imgsize = 300
counter = 0
labels = ['hello', 'ILY', 'okay', 'peace', 'thank you']


folder = r"C:\Users\91997\Desktop\Project\Project X\data\thank you"
if not os.path.exists(folder):
    os.makedirs(folder)

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image.")
        break

    hands, img = detector.findHands(img) 
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']


        imgWhite = np.ones((imgsize, imgsize, 3), np.uint8) * 255


        y1 = max(0, y - offset)
        y2 = min(img.shape[0], y + h + offset)
        x1 = max(0, x - offset)
        x2 = min(img.shape[1], x + w + offset)
        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size == 0:
            print("Invalid crop region, skipping...")
            continue


        aspectratio = h / w
        if aspectratio > 1:  
            k = imgsize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgsize))
            wGap = math.ceil((imgsize - wCal) / 2)
            imgWhite[:, wGap:wGap + wCal] = imgResize
        else:  
            k = imgsize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgsize, hCal))
            hGap = math.ceil((imgsize - hCal) / 2)
            imgWhite[hGap:hGap + hCal, :] = imgResize


        prediction, index = classifier.getPrediction(imgWhite, draw=False)


        cv2.rectangle (img, (x - offset, y - offset - 70), 
                      (x - offset + 400, y - offset + 60 - 50), 
                      (255, 0, 255), cv2.FILLED)
        cv2.putText(img, labels[index], (x, y - 30), 
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 0), 2)
        cv2.rectangle(img, (x - offset, y - offset), 
                      (x + w + offset, y + h + offset), 
                      (0, 255,0), 3)


        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', imgWhite)

    cv2.imshow("Image", img)


    key = cv2.waitKey(1)
    if key == ord('s'):  
        counter += 1
        filename = os.path.join(folder, f'image_{time.time()}.jpg')
        cv2.imwrite(filename, imgWhite)
        print(f"Image saved: {filename}")
    elif key == ord('q'):  
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()

