import argparse
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Экспорт модели YOLO в TensorRT (.engine) или ONNX (.onnx)")
    parser.add_argument("--weights", default="models/best.pt", help="Путь к .pt весам")
    parser.add_argument("--format", default="engine", choices=["engine", "onnx"], help="Формат экспорта")
    args = parser.parse_args()

    cfg = load_config("config.yaml")
    has_cuda = torch.cuda.is_available()
    device = 0 if has_cuda else "cpu"

    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format=args.format,
            imgsz=cfg.model.img_size,
            half=has_cuda,
            device=device,
        )
    )

    target = Path("models") / exported_path.name
    if exported_path.resolve() != target.resolve():
        shutil.move(str(exported_path), str(target))

    print(f"[Export] Модель сохранена в: {target}")
    print(f"[Export] Не забудьте указать weights_path: '{target.as_posix()}' в config.yaml")


if __name__ == "__main__":
    main()