import cv2
import numpy as np

PLATE_WIDTH = 450
PLATE_HEIGHT = 140


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[1] = pts[np.argmin(d)]
    rect[2] = pts[np.argmax(s)]
    rect[3] = pts[np.argmax(d)]
    return rect


def order_points(pts):
    # pts is (4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def align_plate(plate_info):
    pts = plate_info["contour"].astype("float32")
    crop = plate_info["crop"]
    
    if crop is None or crop.size == 0:
        return crop

    # Order the 4 points of the rotated rectangle
    src = order_points(pts)
    
    # Adjust src points to be relative to the axis-aligned bounding box (bbox)
    # The crop starts at bbox[0], bbox[1]
    x, y, w, h = plate_info["bbox"]
    src[:, 0] -= x
    src[:, 1] -= y
    
    # Target points for a standard horizontal plate
    dst = np.array([
        [0, 0],
        [PLATE_WIDTH - 1, 0],
        [PLATE_WIDTH - 1, PLATE_HEIGHT - 1],
        [0, PLATE_HEIGHT - 1]
    ], dtype="float32")

    try:
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(crop, M, (PLATE_WIDTH, PLATE_HEIGHT))
        return warped
    except:
        # Fallback to simple resize if something goes wrong
        return cv2.resize(crop, (PLATE_WIDTH, PLATE_HEIGHT))
