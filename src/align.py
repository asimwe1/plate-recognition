import cv2
import numpy as np

PLATE_WIDTH = 450
PLATE_HEIGHT = 140


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]     # top-left
    rect[1] = pts[np.argmin(d)]     # top-right
    rect[2] = pts[np.argmax(s)]     # bottom-right
    rect[3] = pts[np.argmax(d)]     # bottom-left
    return rect


def align_plate(plate_info):
    pts = plate_info["contour"].reshape(4, 2).astype("float32")
    src = order_points(pts)

    dst = np.array([
        [0, 0],
        [PLATE_WIDTH - 1, 0],
        [PLATE_WIDTH - 1, PLATE_HEIGHT - 1],
        [0, PLATE_HEIGHT - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(plate_info["crop"], M, (PLATE_WIDTH, PLATE_HEIGHT))

    if warped.size == 0:
        return plate_info["crop"]

    return warped
