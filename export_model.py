import argparse
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Экспорт модели под текущую видеокарту")
    parser.add_argument("--weights", default="models/best.pt", help="Путь к .pt весам")
    parser.add_argument("--format", default="auto", choices=["auto", "onnx", "engine"], help="Формат экспорта")
    args = parser.parse_args()

    cfg = load_config("config.yaml")
    has_cuda = torch.cuda.is_available()

    if args.format == "auto":
        if has_cuda:
            try:
                import tensorrt  # noqa: F401
                target_fmt = "engine"
            except ImportError:
                print("[Export] TensorRT не установлен, экспортирую в ONNX (для .pt у вас уже работает CUDA FP16).")
                target_fmt = "onnx"
        else:
            target_fmt = "onnx"
    else:
        target_fmt = args.format

    if target_fmt == "engine" and not has_cuda:
        raise RuntimeError("TensorRT (.engine) доступен только на NVIDIA с CUDA.")

    device = 0 if has_cuda else "cpu"
    use_half = (target_fmt == "engine") and has_cuda

    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format=target_fmt,
            imgsz=cfg.model.img_size,
            half=use_half,
            simplify=True,
            device=device,
        )
    )

    target_dir = Path("models")
    target_dir.mkdir(exist_ok=True)
    target = target_dir / exported_path.name

    if exported_path.resolve() != target.resolve():
        shutil.move(str(exported_path), str(target))

    print(f"[Export] Готово: {target}")


if __name__ == "__main__":
    main()