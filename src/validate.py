import re

PLATE_PATTERNS = [
    re.compile(r"^R[A-Z]{2}\d{3}[A-Z]$"),
    re.compile(r"^R[A-Z]{2}\s\d{3}\s[A-Z]$"),
    re.compile(r"^\d{2}\s?[A-Z]{1,3}\s?\d{2,4}$"),
    re.compile(r"^[A-Z]{1,3}\s?\d{2,4}\s?[A-Z]{0,3}$"),
]


def format_plate(text):
    text = re.sub(r"\s+", "", text).upper()
    if len(text) == 7 and text[0] == "R":
        return f"{text[:3]} {text[3:6]} {text[6]}"
    return text


def validate_plate(text):
    if not text or len(text) < 4:
        return False, ""

    cleaned = re.sub(r"[^A-Z0-9]", "", text).upper()
    
    # Optimized Rwanda Match: handle common character confusions
    # R[A-Z]{2}\d{3}[A-Z] -> R[A-Z801]{2}\d{3}[A-Z71]
    R_PATTERN = re.compile(r"R[A-Z0-9]{2}[0-9]{3}[A-Z0-9]")
    
    match = R_PATTERN.search(cleaned)
    if match:
        return True, format_plate(match.group(0))

    # General Fallback: at least 5 chars, some letters, some digits
    if len(cleaned) >= 5:
        letters = sum(1 for c in cleaned if c.isalpha())
        digits = sum(1 for c in cleaned if c.isdigit())
        if letters >= 1 and digits >= 2:
            return True, cleaned

    return False, ""
