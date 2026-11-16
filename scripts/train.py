"""Fine-tune a lightweight Ultralytics YOLO model on prepared data."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.road_damage.dataset import validate_yolo_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/rdd2022/data.yaml")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, ...")
    parser.add_argument("--resume", action="store_true", help="Resume from the supplied checkpoint/run.")
    parser.add_argument("--output", default="models/best.pt")
    args = parser.parse_args()
    data_root = Path(args.data).parent
    report = validate_yolo_dataset(data_root)
    if not report["valid"]:
        raise SystemExit(f"Dataset validation failed: {report}")
    from ultralytics import YOLO
    model = YOLO(args.weights)
    device = None if args.device == "auto" else args.device
    results = model.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=device, resume=args.resume, project="outputs/training", name="road-damage-yolov8n")
    best = Path(getattr(results, "save_dir", "outputs/training/road-damage-yolov8n")) / "weights" / "best.pt"
    if not best.exists():
        best = Path("outputs/training/road-damage-yolov8n/weights/best.pt")
    if not best.exists():
        raise SystemExit(f"Training completed without a best checkpoint at {best}")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Saved best checkpoint to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
