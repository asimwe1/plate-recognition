# Car Number Plate Extraction (ANPR)

Automatic Number Plate Recognition system for Rwandan plates using classical computer vision. Built following the methodology from **"Car Number Plate Extraction in Three Steps"** by Gabriel Baziramwabo.

## Pipeline

```
Camera/Video/Image → Detection → Alignment → OCR → Validation → Temporal Confirmation → Save
```

| Stage | File | Description |
|-------|------|-------------|
| Detection | `src/detect.py` | Grayscale → Bilateral Filter → Canny → Contour filtering (4-sided, aspect ratio 2.0–5.0) |
| Alignment | `src/align.py` | Perspective transform to 450×140 flat plate using ordered corner points |
| OCR | `src/ocr.py` | Otsu thresholding → Tesseract (PSM 7, alphanumeric whitelist) → Character confusion correction |
| Validation | `src/validate.py` | Regex match for Rwanda plates (e.g. `RAA 123 A`) |
| Temporal | `src/temporal.py` | Confirms plate across 5 frames (≥3 matches), 10s cooldown |
| Orchestrator | `src/camera.py` | Captures input, runs full pipeline, saves results |

## Requirements

- Python 3.8+
- Tesseract OCR (`sudo apt install tesseract-ocr`)
- Webcam (for live mode)

## Installation

```bash
git clone https://github.com/asimwe1/plate-rec.git
cd plate-rec
pip install -r requirements.txt
sudo apt install tesseract-ocr
```

## Usage

### Live Webcam
```bash
python src/camera.py --camera
```

### Video File
```bash
python src/camera.py --video path/to/video.mp4
```

### Single Image
```bash
python src/camera.py --image path/to/car.jpg
```

Press `q` to quit the live/video window.

## Output

- Detected plates are saved to `data/plates.csv` with timestamps
- Screenshots are saved to `screenshots/` folder

## Project Structure

```
plate-rec/
├── README.md
├── requirements.txt
├── data/
│   └── plates.csv
├── screenshots/
└── src/
    ├── camera.py
    ├── detect.py
    ├── align.py
    ├── ocr.py
    ├── validate.py
    └── temporal.py
```

## Screenshots

Results from real-world testing:

*(Add your test screenshots here after running the system)*

## Design

- **CPU-only** — no GPU or deep learning needed
- **Classical CV** — OpenCV contour detection + Tesseract OCR
- **Rwanda plates** — validates format `R[A-Z][A-Z] [0-9][0-9][0-9] [A-Z]`
- **Temporal filtering** — reduces false positives by confirming across multiple frames

## Author

[asimwe1](https://github.com/asimwe1)
