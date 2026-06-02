import cv2
from cvzone.HandTrackingModule import HandDetector
import math
import numpy as np
import cvzone


# WEBCAM SETUP
cap = cv2.VideoCapture(0)

# Ukuran webcam
cap.set(3, 1280)
cap.set(4, 720)

# HAND DETECTOR
detector = HandDetector(detectionCon=0.8, maxHands=1)

# DATA KONVERSI PIXEL → CM
# x = jarak pixel
x = [300, 245, 200, 170, 145, 130, 112,
     103, 93, 87, 80, 75, 70, 67, 62, 59, 57]

# y = jarak cm
y = [20, 25, 30, 35, 40, 45, 50,
     55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

# Polynomial Regression
coff = np.polyfit(x, y, 2)

# LOOP PROGRAM
while True:

    # Ambil frame webcam
    success, img = cap.read()

    # Mirror webcam
    img = cv2.flip(img, 1)

    # Cari tangan
    hands, img = detector.findHands(img, draw=False)

    # Jika tangan terdeteksi
    if hands:

        # Ambil data tangan pertama
        hand = hands[0]

        # Landmark tangan
        lmList = hand['lmList']

        # Bounding box
        x, y, w, h = hand['bbox']

        # Titik landmark
        x1, y1, z1 = lmList[5]
        x2, y2, z2 = lmList[17]

        # Hitung jarak pixel
        distance = int(math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2))

        # Konversi ke cm
        A, B, C = coff
        distanceCM = A * distance ** 2 + B * distance + C

        # Gambar kotak tangan
        cv2.rectangle(img,
                      (x, y),
                      (x + w, y + h),
                      (255, 0, 255),
                      3)

        # Tampilkan hasil cm
        cvzone.putTextRect(img,
                           f'{int(distanceCM)} cm',
                           (x + 5, y - 10))

    # Tampilkan window
    cv2.imshow("Hand Distance Measurement", img)

    # Tombol keluar
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

# Tutup webcam
cap.release()
cv2.destroyAllWindows()