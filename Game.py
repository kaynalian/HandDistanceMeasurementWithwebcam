import random
import cv2
from cvzone.HandTrackingModule import HandDetector
import math
import numpy as np
import cvzone
import time


# WEBCAM SETUP=
cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

# HAND DETECTOR
detector = HandDetector(detectionCon=0.8, maxHands=1)

# DATA KONVERSI PIXEL → CM

x = [300, 245, 200, 170, 145, 130, 112,
     103, 93, 87, 80, 75, 70, 67, 62, 59, 57]

y = [20, 25, 30, 35, 40, 45, 50,
     55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

coff = np.polyfit(x, y, 2)


# GAME VARIABLES
cx, cy = 250, 250

color = (255, 0, 255)

counter = 0
score = 0

timeStart = time.time()
totalTime = 20

# LOOP PROGRAM
while True:

    success, img = cap.read()

    # Mirror webcam
    img = cv2.flip(img, 1)

    # Jika waktu masih berjalan
    if time.time() - timeStart < totalTime:

        # Cari tangan
        hands, img = detector.findHands(img, draw=False)

        # Jika tangan terdeteksi
        if hands:

            hand = hands[0]

            lmList = hand['lmList']

            x, y, w, h = hand['bbox']

            # Titik tangan
            x1, y1, z1 = lmList[5]
            x2, y2, z2 = lmList[17]

            # Hitung jarak
            distance = int(math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2))

            # Konversi ke cm
            A, B, C = coff
            distanceCM = A * distance ** 2 + B * distance + C

            # Jika tangan dekat
            if distanceCM < 40:

                # Jika mengenai target
                if x < cx < x + w and y < cy < y + h:
                    counter = 1

            # Bounding box
            cv2.rectangle(img,
                          (x, y),
                          (x + w, y + h),
                          (255, 0, 255),
                          3)

            # Tampilkan cm
            cvzone.putTextRect(img,
                               f'{int(distanceCM)} cm',
                               (x + 5, y - 10))

        # Animasi klik
        if counter:

            counter += 1
            color = (0, 255, 0)

            if counter == 3:

                # Random posisi baru
                cx = random.randint(100, 1100)
                cy = random.randint(100, 600)

                color = (255, 0, 255)

                score += 1

                counter = 0


        # DRAW TARGET
        cv2.circle(img, (cx, cy), 30, color, cv2.FILLED)

        cv2.circle(img,
                   (cx, cy),
                   10,
                   (255, 255, 255),
                   cv2.FILLED)

        cv2.circle(img,
                   (cx, cy),
                   20,
                   (255, 255, 255),
                   2)

        cv2.circle(img,
                   (cx, cy),
                   30,
                   (50, 50, 50),
                   2)

        # HUD GAME

        # Timer
        cvzone.putTextRect(
            img,
            f'Time: {int(totalTime - (time.time() - timeStart))}',
            (1000, 75),
            scale=3,
            offset=20
        )

        # Score
        cvzone.putTextRect(
            img,
            f'Score: {str(score).zfill(2)}',
            (60, 75),
            scale=3,
            offset=20
        )

    else:

        # Game Over
        cvzone.putTextRect(
            img,
            'Game Over',
            (400, 400),
            scale=5,
            offset=30,
            thickness=7
        )

        cvzone.putTextRect(
            img,
            f'Your Score: {score}',
            (450, 500),
            scale=3,
            offset=20
        )

        cvzone.putTextRect(
            img,
            'Press R to Restart',
            (460, 575),
            scale=2,
            offset=10
        )

    # SHOW WINDOW
    cv2.imshow("Game", img)

    key = cv2.waitKey(1)

    # Restart game
    if key == ord('r'):
        timeStart = time.time()
        score = 0

    # Keluar program
    if key == ord('q'):
        break

# Tutup webcam
cap.release()
cv2.destroyAllWindows()