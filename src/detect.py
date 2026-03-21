import cv2
import numpy as np

MIN_AREA = 500
AR_MIN = 1.5
AR_MAX = 6.0


def detect_plates(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. Sobel-X to find vertical edges
    sobel_x = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x)
    
    # 3. Threshold
    _, thresh = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. Morphological closing (wider to bridge gaps)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
    
    # 5. Clean up noise
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
    
    # 6. Find contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]
    
    plates = []
    h_img, w_img = frame.shape[:2]
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 30000:
            continue
            
        # Use rotated rectangle for better alignment
        rect = cv2.minAreaRect(cnt)
        (x_c, y_c), (w, h), angle = rect
        
        # Ensure w is width and h is height (AR > 1)
        if w < h:
            w, h = h, w
            angle += 90
            
        aspect_ratio = w / float(h) if h > 0 else 0
        
        if 1.5 <= aspect_ratio <= 7.0:
            box = cv2.boxPoints(rect)
            box = np.array(box, dtype="int")
            
            # Get axis-aligned bounding box for the crop
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad_w, pad_h = int(bw * 0.1), int(bh * 0.1)
            y1, y2 = max(0, y-pad_h), min(h_img, y+bh+pad_h)
            x1, x2 = max(0, x-pad_w), min(w_img, x+bw+pad_w)
            
            plates.append({
                "contour": box, # Rotated 4 points
                "bbox": (x, y, bw, bh),
                "crop": frame[y1:y2, x1:x2].copy(),
                "rect": rect
            })

    return plates
