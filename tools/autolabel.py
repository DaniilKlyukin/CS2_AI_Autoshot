import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset_ops import run_autolabel


def main():
    parser = argparse.ArgumentParser(description="Авторазметка изображений в формат YOLO")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--mode", required=True, choices=["coco_ct", "coco_t", "custom"])
    parser.add_argument("--weights", default=None)
    parser.add_argument("--conf", type=float, default=0.28)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    total, non_empty = run_autolabel(
        images_dir=args.images_dir,
        mode=args.mode,
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        on_progress=lambda cur, tot, msg: print(msg),
    )
    print(f"Готово: {total} кадров, с объектами: {non_empty}")


if __name__ == "__main__":
    main()