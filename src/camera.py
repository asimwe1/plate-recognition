import cv2
import csv
import os
import sys
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from detect import detect_plates
from align import align_plate
from ocr import read_plate
from validate import validate_plate
from temporal import TemporalConfirm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "plates.csv")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")


def save_result(plate_text, frame):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_exists = os.path.isfile(CSV_PATH)

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Plate Number", "Timestamp"])
        writer.writerow([plate_text, timestamp])

    fname = f"{plate_text}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(os.path.join(SCREENSHOT_DIR, fname), frame)
    print(f"[SAVED] {plate_text} at {timestamp}")


def process_frame(frame, temporal):
    plates = detect_plates(frame)
    results = []

    for plate_info in plates:
        aligned = align_plate(plate_info)
        text = read_plate(aligned)
        valid, formatted = validate_plate(text)

        x, y, w, h = plate_info["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if valid:
            cv2.putText(frame, formatted, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            confirmed = temporal.update(formatted)
            if confirmed:
                save_result(confirmed, frame)
                results.append(confirmed)
        else:
            if text:
                cv2.putText(frame, f"? {text}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return frame, results


def run_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam")
        return

    temporal = TemporalConfirm()
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, _ = process_frame(frame, temporal)
        cv2.imshow("ANPR - Live Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_video(path):
    if not os.path.isfile(path):
        print(f"Error: video file not found: {path}")
        return

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: cannot open video: {path}")
        return

    temporal = TemporalConfirm()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = int(1000 / fps)
    print(f"Processing video: {path}")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, results = process_frame(frame, temporal)
        cv2.imshow("ANPR - Video", frame)

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Video processing complete")


def run_image(path):
    if not os.path.isfile(path):
        print(f"Error: image file not found: {path}")
        return

    frame = cv2.imread(path)
    if frame is None:
        print(f"Error: cannot read image: {path}")
        return

    temporal = TemporalConfirm()
    for _ in range(5):
        temporal.update("")

    plates = detect_plates(frame)
    print(f"Detected {len(plates)} plate(s)")

    for plate_info in plates:
        aligned = align_plate(plate_info)
        text = read_plate(aligned)
        valid, formatted = validate_plate(text)

        x, y, w, h = plate_info["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if valid:
            cv2.putText(frame, formatted, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            save_result(formatted, frame)
        else:
            cv2.putText(frame, f"Raw: {text}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    cv2.imshow("ANPR - Image", frame)
    print("Press any key to close")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ANPR - Car Number Plate Extraction")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", action="store_true", help="use live webcam feed")
    group.add_argument("--video", type=str, help="path to a video file")
    group.add_argument("--image", type=str, help="path to an image file")
    args = parser.parse_args()

    if args.video:
        run_video(args.video)
    elif args.image:
        run_image(args.image)
    else:
        run_camera()
