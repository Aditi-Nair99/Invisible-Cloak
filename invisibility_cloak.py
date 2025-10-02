import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)
time.sleep(2)
background = 0

# Capture background frame for 60 iterations
for i in range(60):
    ret, background = cap.read()
background = np.flip(background, axis=1)

# Define HSV range for dark blue color
lower_blue = np.array([100, 80, 20])
upper_blue = np.array([140, 255, 255])

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break
    img = np.flip(img, axis=1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Create mask for dark blue color
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Noise removal and mask refinement
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    mask_inv = cv2.bitwise_not(mask)

    # Segment out cloak and replace with background
    res1 = cv2.bitwise_and(background, background, mask=mask)
    res2 = cv2.bitwise_and(img, img, mask=mask_inv)
    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)

    cv2.imshow('Invisible Cloak (Dark Blue only)', final_output)

    if cv2.waitKey(1) == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
