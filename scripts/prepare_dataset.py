"""Convert and split a locally obtained RDD2022 India subset for YOLO.

The script never downloads or invents annotations. It accepts either an
already-converted YOLO layout or common Pascal VOC XML files.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_damage.annotations import clamp_box, to_yolo_line
from src.road_damage.config import CLASS_NAMES
from src.road_damage.dataset import split_image_paths
from src.road_damage.dataset import validate_yolo_dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
NAME_TO_ID = {name: index for index, name in CLASS_NAMES.items()}


def find_label(image: Path, source: Path) -> Path | None:
    candidates = [image.with_suffix(suffix) for suffix in (".txt", ".xml", ".json")]
    if image.parent.parent != image.parent:
        split_root = image.parent.parent
        candidates += [split_root / "labels" / image.with_suffix(".txt").name]
        candidates += [split_root / "annotations" / "xmls" / f"{image.stem}.xml", split_root / "annotations" / f"{image.stem}.xml"]
    candidates += [source / "annotations" / "xmls" / f"{image.stem}.xml", source / "annotations" / f"{image.stem}.xml"]
    return next((path for path in candidates if path.exists()), None)


def convert_voc(path: Path, width: int, height: int) -> list[str]:
    root = ET.parse(path).getroot()
    lines: list[str] = []
    for object_node in root.findall("object"):
        name = object_node.findtext("name", "").strip()
        if name not in NAME_TO_ID:
            continue
        box = object_node.find("bndbox")
        if box is None:
            continue
        values = [float(box.findtext(tag, "0")) for tag in ("xmin", "ymin", "xmax", "ymax")]
        clipped = clamp_box(*values, width, height)
        if clipped:
            lines.append(to_yolo_line(NAME_TO_ID[name], clipped, width, height))
    return lines


def read_labels(image: Path, source: Path) -> list[str]:
    annotation = find_label(image, source)
    if annotation is None:
        raise ValueError(f"No annotation found for {image.name}")
    if annotation.suffix == ".txt":
        return [line for line in annotation.read_text(encoding="utf-8").splitlines() if line.strip()]
    if annotation.suffix == ".xml":
        image_data = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if image_data is None:
            raise ValueError(f"Unable to decode {image}")
        height, width = image_data.shape[:2]
        return convert_voc(annotation, width, height)
    raise ValueError(f"JSON annotations require an explicit schema adapter: {annotation}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Extracted RDD2022 source directory")
    parser.add_argument("--output", default="data/rdd2022")
    parser.add_argument("--country", default="India", help="Country token in filenames; use an empty value to include all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    if not source.exists():
        raise SystemExit(f"Source directory does not exist: {source}")
    images = sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS and (not args.country or args.country.lower() in path.name.lower()))
    if not images:
        raise SystemExit("No matching images found. Check the extracted archive and --country filter.")
    splits = split_image_paths(images, args.train, args.val, args.seed)
    failures: list[str] = []
    for split, split_images in splits.items():
        for image in split_images:
            try:
                lines = read_labels(image, source)
                destination_image = output / "images" / split / image.name
                destination_label = output / "labels" / split / f"{image.stem}.txt"
                destination_image.parent.mkdir(parents=True, exist_ok=True)
                destination_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, destination_image)
                destination_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            except (OSError, ValueError, ET.ParseError) as exc:
                failures.append(f"{image}: {exc}")
    output.mkdir(parents=True, exist_ok=True)
    data_yaml = {"path": str(output.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": list(CLASS_NAMES.values())}
    (output / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    report = validate_yolo_dataset(output)
    print({"split_counts": {name: len(paths) for name, paths in splits.items()}, "failures": failures, "validation": report})
    if failures or not report["valid"]:
        print("Dataset preparation failed. Fix source annotations before training.")
        return 1
    print(f"Prepared valid dataset at {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
