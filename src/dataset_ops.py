import random
import shutil
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def run_autolabel(
    images_dir: str,
    mode: str,
    weights: Optional[str] = None,
    conf: float = 0.28,
    imgsz: int = 640,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, int]:
    """
    Авторазметка изображений в формат YOLO.
    mode: 'coco_ct' | 'coco_t' | 'custom'
    Возвращает (всего_картинок, с_найденными_объектами).
    """
    img_dir = Path(images_dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"Папка не найдена: {img_dir}")

    if weights:
        weights_path = weights
    elif mode in ("coco_ct", "coco_t"):
        weights_path = "yolo26l.pt"
    else:
        weights_path = "models/best.pt"

    device = 0 if torch.cuda.is_available() else "cpu"
    if on_progress:
        on_progress(0, 1, f"Загрузка модели {weights_path} (device={device})...")

    model = YOLO(weights_path)
    (img_dir / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    total = len(images)
    if total == 0:
        return 0, 0

    coco_only = mode in ("coco_ct", "coco_t")
    fixed_cls = 0 if mode == "coco_ct" else 1
    non_empty = 0

    for idx, img_path in enumerate(images, start=1):
        results = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            classes=[0] if coco_only else None,
            device=device,
            verbose=False,
        )

        lines: List[str] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for (xc, yc, w, h), c in zip(xywhn, cls_ids):
                out_cls = fixed_cls if coco_only else int(c)
                lines.append(f"{out_cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        if lines:
            non_empty += 1

        img_path.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")

        if on_progress and (idx % 5 == 0 or idx == total):
            on_progress(idx, total, f"Размечено {idx}/{total} (с игроками: {non_empty})")

    return total, non_empty


def run_prepare_dataset(
    source_dirs: List[str],
    out_dataset_dir: str = "dataset",
    val_split: float = 0.15,
    clear_existing: bool = True,
) -> Tuple[int, int, str]:
    """
    Собирает проверенные картинки и .txt из source_dirs в train/val и генерирует data.yaml.
    Возвращает (train_count, val_count, data_yaml_path).
    """
    out_dir = Path(out_dataset_dir)
    pairs = []

    for src in source_dirs:
        src_path = Path(src)
        if not src_path.exists():
            continue
        for img_path in src_path.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            txt_path = img_path.with_suffix(".txt")
            pairs.append((img_path, txt_path if txt_path.exists() else None, src_path.name))

    if not pairs:
        raise ValueError("Не найдено ни одной картинки в указанных исходных папках.")

    if clear_existing:
        for sub in ("images", "labels"):
            target = out_dir / sub
            if target.exists():
                shutil.rmtree(target)

    random.seed(42)
    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * val_split))
    train_count = len(pairs) - val_count

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for idx, (img_path, txt_path, prefix) in enumerate(pairs):
        split = "val" if idx < val_count else "train"
        new_stem = f"{prefix}_{img_path.stem}"

        shutil.copy2(img_path, out_dir / "images" / split / f"{new_stem}{img_path.suffix}")
        out_label = out_dir / "labels" / split / f"{new_stem}.txt"
        if txt_path is not None:
            shutil.copy2(txt_path, out_label)
        else:
            out_label.write_text("", encoding="utf-8")

    data_yaml_path = out_dir / "data.yaml"
    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": {0: "CT", 1: "T"},
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    return train_count, val_count, str(data_yaml_path)


def pack_dataset_zip(dataset_dir: str = "dataset", out_zip: str = "dataset.zip") -> str:
    """Упаковывает только data.yaml, images/ и labels/ (без raw_session и temp_videos) для Google Colab."""
    base = Path(dataset_dir)
    if not (base / "data.yaml").exists() or not (base / "images").exists():
        raise FileNotFoundError("Сначала соберите датасет (data.yaml и images/ не найдены).")

    zip_path = Path(out_zip).resolve()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(base / "data.yaml", arcname="data.yaml")
        for sub in ("images", "labels"):
            sub_dir = base / sub
            if sub_dir.exists():
                for file_path in sub_dir.rglob("*"):
                    if file_path.is_file():
                        zf.write(file_path, arcname=str(file_path.relative_to(base)))
    return str(zip_path)


def run_convert_legacy_masks(
    src_images_dir: str,
    src_masks_dir: str,
    out_dir: str = "dataset/raw_session/legacy_converted",
    min_box_area: int = 16,
) -> int:
    """Конвертирует старые сине-красные маски (v1) в формат YOLO (.txt рядом с картинкой)."""
    img_dir = Path(src_images_dir)
    mask_dir = Path(src_masks_dir)
    if not img_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError("Укажите существующие папки images и masks.")

    palette_rgb = np.array([[0, 0, 0], [0, 0, 255], [255, 0, 0]], dtype=np.float32)

    img_files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    mask_files = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    common_stems = sorted(set(img_files.keys()) & set(mask_files.keys()))
    if not common_stems:
        raise ValueError("Совпадающих по имени пар image + mask не найдено.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    for stem in common_stems:
        src_img = img_files[stem]
        src_mask = mask_files[stem]
        shutil.copy2(src_img, out_path / src_img.name)

        # imdecode через read_bytes — работает с русскими буквами в путях на Windows
        raw = np.frombuffer(src_mask.read_bytes(), dtype=np.uint8)
        mask_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if mask_bgr is None:
            continue

        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        h, w = mask_rgb.shape[:2]
        dists = np.linalg.norm(mask_rgb[:, :, None, :] - palette_rgb[None, None, :, :], axis=-1)
        class_map = np.argmin(dists, axis=-1)

        lines = []
        for mask_cls, yolo_cls in [(1, 0), (2, 1)]:
            binary = (class_map == mask_cls).astype(np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for i in range(1, num_labels):
                x, y, bw, bh, area = stats[i]
                if area < min_box_area or bw < 3 or bh < 3:
                    continue
                xc = (x + bw / 2.0) / w
                yc = (y + bh / 2.0) / h
                lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}")

        (out_path / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    return len(common_stems)