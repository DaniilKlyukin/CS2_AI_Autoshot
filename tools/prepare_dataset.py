import random
import shutil
from pathlib import Path
import yaml

# Папки с проверенными картинками и .txt разметкой (можно добавлять любые папки)
SOURCE_DIRS = [
    Path("dataset/raw_session/ct_only"),
    Path("dataset/raw_session/t_only"),
    Path("dataset/raw_session/mixed"),
]
OUT_DATASET_DIR = Path("dataset")
VAL_SPLIT = 0.15
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def main():
    pairs = []
    for src_dir in SOURCE_DIRS:
        if not src_dir.exists():
            continue
        for img_path in src_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            txt_path = img_path.with_suffix(".txt")
            # Если .txt нет, считаем картинку пустой (Hard Negative)
            pairs.append((img_path, txt_path if txt_path.exists() else None, src_dir.name))

    if not pairs:
        print("Картинки не найдены! Проверьте SOURCE_DIRS.")
        return

    print(f"Найдено изображений для сборки: {len(pairs)}")
    random.seed(42)
    random.shuffle(pairs)

    val_count = max(1, int(len(pairs) * VAL_SPLIT))

    for split in ("train", "val"):
        (OUT_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for idx, (img_path, txt_path, prefix) in enumerate(pairs):
        split = "val" if idx < val_count else "train"
        # Префикс папки защищает от случайного совпадения имён файлов
        new_stem = f"{prefix}_{img_path.stem}"

        shutil.copy2(img_path, OUT_DATASET_DIR / "images" / split / f"{new_stem}{img_path.suffix}")
        out_label = OUT_DATASET_DIR / "labels" / split / f"{new_stem}.txt"
        if txt_path is not None:
            shutil.copy2(txt_path, out_label)
        else:
            out_label.write_text("", encoding="utf-8")

    data_yaml = {
        "path": str(OUT_DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": {0: "CT", 1: "T"},
    }
    with open(OUT_DATASET_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Готово! train: {len(pairs) - val_count}, val: {val_count}. Конфиг: {OUT_DATASET_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()