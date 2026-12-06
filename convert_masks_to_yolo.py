import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

# Настройки путей
SRC_IMAGES_DIR = Path("images")
SRC_MASKS_DIR = Path("masks")
OUT_DATASET_DIR = Path("dataset")
VAL_SPLIT = 0.15
MIN_BOX_AREA = 20  # Игнорировать мусорные пятна меньше 20 пикселей

# Маппинг цветов в RGB (как в вашем старом коде)
# 0: фон, 1: CT (синий), 2: T (красный)
PALETTE_RGB = np.array([
    [0, 0, 0],
    [0, 0, 255],
    [255, 0, 0],
], dtype=np.float32)


def mask_to_yolo_labels(mask_path: Path):
    mask_bgr = cv2.imread(str(mask_path))
    if mask_bgr is None:
        return []
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    h, w = mask_rgb.shape[:2]

    # Для каждого пикселя ищем ближайший цвет (0 - фон, 1 - CT, 2 - T)
    dists = np.linalg.norm(mask_rgb[:, :, None, :] - PALETTE_RGB[None, None, :, :], axis=-1)
    class_map = np.argmin(dists, axis=-1)

    yolo_lines = []
    # 1 -> YOLO class 0 (CT), 2 -> YOLO class 1 (T)
    for mask_cls, yolo_cls in [(1, 0), (2, 1)]:
        binary = (class_map == mask_cls).astype(np.uint8)
        # Слегка склеиваем разрывы силуэта (например, оторванную ступню/оружие)
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for i in range(1, num_labels):  # 0 — это фон
            x, y, bw, bh, area = stats[i]
            if area < MIN_BOX_AREA or bw < 3 or bh < 3:
                continue

            xc = (x + bw / 2.0) / w
            yc = (y + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

    return yolo_lines


def main():
    img_files = {p.stem: p for p in SRC_IMAGES_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    mask_files = {p.stem: p for p in SRC_MASKS_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}

    common_stems = sorted(set(img_files.keys()) & set(mask_files.keys()))
    print(f"Найдено совпавших пар: {len(common_stems)}")

    if not common_stems:
        print("Не найдено совпадающих пар! Проверьте имена файлов.")
        return

    random.seed(42)
    random.shuffle(common_stems)
    val_count = max(1, int(len(common_stems) * VAL_SPLIT))
    val_stems = set(common_stems[:val_count])

    for split in ["train", "val"]:
        (OUT_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for stem in common_stems:
        split = "val" if stem in val_stems else "train"
        src_img = img_files[stem]
        src_mask = mask_files[stem]

        shutil.copy2(src_img, OUT_DATASET_DIR / "images" / split / src_img.name)

        labels = mask_to_yolo_labels(src_mask)
        label_path = OUT_DATASET_DIR / "labels" / split / f"{stem}.txt"
        label_path.write_text("\n".join(labels), encoding="utf-8")

    data_yaml = {
        "path": str(OUT_DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "CT",
            1: "T",
        },
    }
    with open(OUT_DATASET_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    print("Конвертация завершена! Датасет готов в папке 'dataset/'.")


if __name__ == "__main__":
    main()