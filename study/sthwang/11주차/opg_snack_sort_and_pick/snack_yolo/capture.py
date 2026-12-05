"""Capture burst photos from a camera and record bounding boxes in boxes_hd.csv."""

import argparse
import csv
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
CLASSES = ("Kancho", "Seereal", "Chocosong", "Nothing")
CSV_FIELDS = ("class", "first", "last", "left", "top", "right", "bottom")


def load_existing_boxes(boxes_path):
    """Load existing rows keyed by (class, first) to support resuming."""
    if not boxes_path.exists():
        return {}
    with boxes_path.open(newline="") as stream:
        return {(r["class"], int(r["first"])): r for r in csv.DictReader(stream)}


def save_boxes(boxes_path, rows_by_key):
    """Write all recorded bounding box rows sorted by class order and frame index."""
    boxes_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows_by_key.values(),
        key=lambda r: (CLASSES.index(r["class"]), int(r["first"])),
    )
    with boxes_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)


def capture_burst(cap, class_dir, first, count):
    """Capture `count` frames from the camera and save them as `<index>.jpg`."""
    class_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for offset in range(count):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from camera.")
        cv2.imwrite(str(class_dir / f"{first + offset}.jpg"), frame)
        frames.append(frame)
        time.sleep(0.05)
    return frames


def select_box(frame, class_name, first, last):
    """Prompt the user to draw a bounding box on `frame` and return (x1, y1, x2, y2)."""
    title = f"Select {class_name} ({first}-{last}) - ENTER/SPACE: OK, C: Cancel"
    x, y, w, h = cv2.selectROI(title, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(title)
    if w <= 0 or h <= 0:
        return None
    return (int(x), int(y), int(x + w), int(y + h))


def run_capture(camera_index, output_dir, boxes_path, burst_size, num_bursts):
    """Interactive loop to capture 55 photos per class and label each 5-frame burst."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    rows_by_key = load_existing_boxes(boxes_path)
    preview_win = "Camera Capture (SPACE: Capture, Q: Quit)"
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)

    try:
        for class_name in CLASSES:
            class_dir = output_dir / class_name
            for burst_idx in range(num_bursts):
                first = burst_idx * burst_size
                last = first + burst_size - 1
                already_done = all(
                    (class_dir / f"{i}.jpg").exists() for i in range(first, last + 1)
                ) and (class_name == "Nothing" or (class_name, first) in rows_by_key)
                if already_done:
                    continue

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Failed to read frame from camera.")
                    display = frame.copy()
                    h, w = display.shape[:2]
                    status = (
                        f"[{class_name}] Group {burst_idx + 1}/{num_bursts} "
                        f"({first}~{last}) | {w}x{h}"
                    )
                    cv2.putText(
                        display, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )
                    cv2.putText(
                        display, "SPACE: Capture 5 frames | Q: Quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                    )
                    cv2.imshow(preview_win, display)
                    key = cv2.waitKey(1) & 0xFF

                    if key in (ord("q"), 27):
                        print("Capture paused by user. Progress has been saved.")
                        return
                    if key == ord(" "):
                        frames = capture_burst(cap, class_dir, first, burst_size)
                        if class_name == "Nothing":
                            print(f"Saved {class_name} {first}~{last}")
                            break
                        box = select_box(frames[0], class_name, first, last)
                        if box is None:
                            print("Box selection cancelled; please capture this group again.")
                            continue
                        rows_by_key[(class_name, first)] = {
                            "class": class_name,
                            "first": first,
                            "last": last,
                            "left": box[0],
                            "top": box[1],
                            "right": box[2],
                            "bottom": box[3],
                        }
                        save_boxes(boxes_path, rows_by_key)
                        print(f"Saved {class_name} {first}~{last} box={box}")
                        break
        print(f"All classes captured! Images: {output_dir}, Boxes: {boxes_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument("--output", type=Path, default=HERE.parent / "image_hd")
    parser.add_argument("--boxes", type=Path, default=HERE / "boxes_hd.csv")
    parser.add_argument("--burst-size", type=int, default=5)
    parser.add_argument("--bursts", type=int, default=11)
    args = parser.parse_args()
    run_capture(args.camera, args.output, args.boxes, args.burst_size, args.bursts)

