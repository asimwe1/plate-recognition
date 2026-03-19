import re

PLATE_PATTERNS = [
    re.compile(r"^R[A-Z]{2}\d{3}[A-Z]$"),
    re.compile(r"^R[A-Z]{2}\s\d{3}\s[A-Z]$"),
]


def format_plate(text):
    text = re.sub(r"\s+", "", text).upper()
    if len(text) == 7 and text[0] == "R":
        return f"{text[:3]} {text[3:6]} {text[6]}"
    return text


def validate_plate(text):
    if not text or len(text) < 5:
        return False, ""

    cleaned = re.sub(r"\s+", "", text).upper()

    for pattern in PLATE_PATTERNS:
        if pattern.match(cleaned) or pattern.match(text.upper()):
            formatted = format_plate(cleaned)
            return True, formatted

    return False, ""
