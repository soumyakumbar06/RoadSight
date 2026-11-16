"""Package entry point for a quick dataset validation check."""

from .dataset import validate_yolo_dataset

if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(validate_yolo_dataset(sys.argv[1] if len(sys.argv) > 1 else "data/rdd2022"), indent=2))
