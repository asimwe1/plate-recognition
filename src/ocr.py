import cv2
import pytesseract
import re

TESSERACT_CONFIG = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

CHAR_CORRECTIONS = {
    "O": "0", "I": "1", "S": "5", "B": "8",
    "0": "O", "1": "I", "5": "S", "8": "B"
}


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    resized = cv2.resize(gray, (450, 140))
    _, thresh = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def fix_confusion(text):
    if len(text) < 4:
        return text

    result = list(text)
    for i, ch in enumerate(result):
        if i < 3:
            if ch in "01589":
                result[i] = CHAR_CORRECTIONS.get(ch, ch)
        else:
            if ch in "OISB":
                result[i] = CHAR_CORRECTIONS.get(ch, ch)
    return "".join(result)


def read_plate(image):
    processed = preprocess(image)
    raw = pytesseract.image_to_string(processed, config=TESSERACT_CONFIG)
    cleaned = re.sub(r"[^A-Z0-9]", "", raw.strip().upper())
    corrected = fix_confusion(cleaned)
    return corrected
