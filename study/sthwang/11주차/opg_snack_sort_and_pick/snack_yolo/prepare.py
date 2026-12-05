"""Build a YOLO detection dataset from the annotated 224px snack photos."""

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ("Kancho", "Seereal", "Chocosong")


def write_sample(root, split, name, image, objects):
    h, w = image.shape[:2]
    rows = []
    for name_id, x1, y1, x2, y2 in objects:
        coords = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
        rows.append(f"{name_id} " + " ".join(f"{value:.6f}" for value in coords) + "\n")
    if not cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), image):
        raise OSError(name)
    (root / "labels" / split / f"{name}.txt").write_text("".join(rows))


def prepare(source, output, boxes_path):
    rng = random.Random(53)
    with boxes_path.open() as stream:
        groups = list(csv.DictReader(stream))
    for split in ("train", "val"):
        for folder in ("images", "labels"):
            (output / folder / split).mkdir(parents=True, exist_ok=True)
        samples = {name: [] for name in CLASSES}
        for row in groups:
            name = row["class"]
            first, last = int(row["first"]), int(row["last"])
            # Keep entire camera bursts together, including the Seereal pose change at 14.
            if (first in (10, 35)) != (split == "val"):
                continue
            box = tuple(int(row[k]) for k in ("left", "top", "right", "bottom"))
            for i in range(first, last + 1):
                image = read_photo(source / name / f"{i}.jpg")
                label = (CLASSES.index(name), *box)
                write_sample(output, split, f"{name}_{i}", image, [label])
                samples[name].append((image, label))
        for p in sorted((source / "Nothing").glob("*.jpg")):
            if (int(p.stem) // 5 in (3, 8)) == (split == "val"):
                write_sample(output, split, f"Nothing_{p.stem}", read_photo(p), [])
        for i in range(60 if split == "train" else 12):
            names = rng.sample(CLASSES, 2)
            if i == 0:
                names = ["Kancho", "Seereal"]
            # Place two distinct photos side by side, preserving original box coordinates.
            tiles, objects = [], []
            offset = 0
            for name in names:
                tile, (class_id, x1, y1, x2, y2) = rng.choice(samples[name])
                tiles.append(tile)
                objects.append((class_id, offset + x1, y1, offset + x2, y2))
                offset += tile.shape[1]
            write_sample(output, split, f"pair_{i:02}", np.hstack(tiles), objects)
    (output / "data.yaml").write_text(
        f"path: {json.dumps(str(output.resolve()))}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )


def read_photo(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Expected a readable photo at {path}")
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "image")
    parser.add_argument("--output", type=Path, default=HERE / "dataset")
    parser.add_argument("--boxes", type=Path, default=HERE / "boxes.csv")
    args = parser.parse_args()
    prepare(args.source, args.output, args.boxes)
