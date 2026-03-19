import cv2
import numpy as np

MIN_AREA = 1000
AR_MIN = 2.0
AR_MAX = 5.0


def detect_plates(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    filtered = cv2.bilateralFilter(blur, 11, 17, 17)
    edges = cv2.Canny(filtered, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    plates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            if AR_MIN <= aspect_ratio <= AR_MAX:
                plates.append({
                    "contour": approx,
                    "bbox": (x, y, w, h),
                    "crop": frame[y:y+h, x:x+w]
                })

    return plates
