import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

from src.config import load_config


def main():
    cfg = load_config("config.yaml")
    device = 0 if torch.cuda.is_available() else "cpu"
    data_yaml_abs = str(Path(cfg.train.data_yaml).resolve())

    print(f"[Train] Модель: {cfg.train.base_model} | imgsz={cfg.model.img_size} | device={device}")
    model = YOLO(cfg.train.base_model)

    results = model.train(
        data=data_yaml_abs,
        epochs=cfg.train.epochs,
        imgsz=cfg.model.img_size,
        batch=cfg.train.batch,
        device=device,
        patience=25,
        save=True,
        project=cfg.train.project,
        name=cfg.train.name,
        exist_ok=True,
        # Аугментации, адаптированные под CS2 (вертикальные персонажи, разная дальность и освещение)
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        mosaic=1.0,
        mixup=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        close_mosaic=15,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        target_dir = Path("models")
        target_dir.mkdir(exist_ok=True)
        shutil.copy2(best_weights, target_dir / "best.pt")
        print(f"[Train] Готово! Лучшие веса скопированы в: {target_dir / 'best.pt'}")


if __name__ == "__main__":
    main()