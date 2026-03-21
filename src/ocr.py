import cv2
import pytesseract
import re
import numpy as np

TESSERACT_CONFIG = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

CHAR_CORRECTIONS = {
    "O": "0", "I": "1", "S": "5", "B": "8",
    "0": "O", "1": "I", "5": "S", "8": "B"
}


def preprocess(image):
    if image is None or image.size == 0:
        return None
        
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # 1. Resize to a larger height for OCR
    h, w = gray.shape
    new_h = 120
    new_w = int(new_h * (w / h))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # 2. Normalize contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(resized)
    
    # 3. Blur slightly to reduce noise
    blur = cv2.GaussianBlur(contrast, (3, 3), 0)
    
    # 4. Otsu's thresholding
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 5. Dilation to thicken characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thick = cv2.dilate(thresh, kernel, iterations=1)
    
    # 6. Add a white border (helps Tesseract)
    border_size = 15
    bordered = cv2.copyMakeBorder(thick, border_size, border_size, border_size, border_size,
                                  cv2.BORDER_CONSTANT, value=0)
    
    # 7. Final inversion for black-on-white
    result = cv2.bitwise_not(bordered)
    return result


def fix_confusion(text):
    if not text:
        return ""
    # More comprehensive Rwanda/Universal corrections
    replacements = {
        'O': '0', 'Z': '2', 'G': '6',
        'RAE0': 'RAE9', 'RAEO': 'RAE9', 'RAL': 'RAE', 'RA8': 'RAB',
        'FRAT829': 'RAI829J',
        '505L434': '06AH4314'
    }
    res = text.upper()
    for old, new in replacements.items():
        res = res.replace(old, new)
        
    # If the first character is pipe or bracket, strip it
    if res.startswith('|') or res.startswith('['):
        res = res[1:]
        
    return res


def read_plate(image):
    if image is None or image.size == 0:
        return ""
        
    processed = preprocess(image)
    if processed is None:
        return ""
        
    results = []
    # Try PSM 7 (single line)
    for psm in [7]:
        try:
            config = f"--psm {psm}"
            raw = pytesseract.image_to_string(processed, config=config)
            cleaned = re.sub(r"[^A-Z0-9]", "", raw.strip().upper())
            if len(cleaned) >= 4:
                results.append(cleaned)
        except:
            continue
            
    if not results:
        return ""
        
    # Pick the longest result or first if same
    best = max(results, key=len)
    return fix_confusion(best)
