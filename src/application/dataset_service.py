import random
import shutil
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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
    proj_root = img_dir.parent
    (proj_root / "classes.txt").write_text("CT\nT\n", encoding="utf-8")
    labels_dir = proj_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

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

        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if on_progress and (idx % 5 == 0 or idx == total):
            on_progress(idx, total, f"Размечено {idx}/{total} (с игроками: {non_empty})")

    return total, non_empty


def run_prepare_dataset(
    source_dirs: List[str],
    out_dataset_dir: str = "dataset",
    val_split: float = 0.15,
    clear_existing: bool = True,
) -> Tuple[int, int, int, str]:
    out_dir = Path(out_dataset_dir)
    pairs = []

    for src in source_dirs:
        src_path = Path(src)
        if not src_path.exists():
            continue
        img_folder = src_path / "images"
        if not img_folder.exists():
            img_folder = src_path

        # Если есть папка txt/ (экспорт из X-AnyLabeling), берём разметку строго из неё, иначе из labels/
        label_folder = (src_path / "txt") if (src_path / "txt").exists() else (src_path / "labels")

        for img_path in img_folder.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            txt_path = label_folder / f"{img_path.stem}.txt"
            if not txt_path.exists() and not label_folder.exists():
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
    labeled_count = 0

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for idx, (img_path, txt_path, prefix) in enumerate(pairs):
        split = "val" if idx < val_count else "train"
        new_stem = f"{prefix}_{img_path.stem}"

        shutil.copy2(img_path, out_dir / "images" / split / f"{new_stem}{img_path.suffix}")
        out_label = out_dir / "labels" / split / f"{new_stem}.txt"
        if txt_path is not None:
            content = txt_path.read_text(encoding="utf-8").strip()
            out_label.write_text(content, encoding="utf-8")
            if content:
                labeled_count += 1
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

    return train_count, val_count, labeled_count, str(data_yaml_path)


def pack_dataset_zip(dataset_dir: str = "dataset", out_zip: str = "dataset.zip") -> str:
    base = Path(dataset_dir)
    if not (base / "data.yaml").exists() or not (base / "images").exists():
        raise FileNotFoundError("Сначала соберите датасет (data.yaml и images/ не найдены).")

    colab_yaml = yaml.safe_dump(
        {
            "path": "/content/dataset",
            "train": "images/train",
            "val": "images/val",
            "nc": 2,
            "names": {0: "CT", 1: "T"},
        },
        sort_keys=False,
        allow_unicode=True,
    )

    zip_path = Path(out_zip).resolve()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", colab_yaml)
        for sub in ("images", "labels"):
            sub_dir = base / sub
            if sub_dir.exists():
                for file_path in sub_dir.rglob("*"):
                    if file_path.is_file():
                        zf.write(file_path, arcname=file_path.relative_to(base).as_posix())
    return str(zip_path)
