import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def main():
    parser = argparse.ArgumentParser(description="Авторазметка изображений в формат YOLO")
    parser.add_argument("--images_dir", required=True, help="Папка с картинками (например, dataset/raw_session/ct_only)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["coco_ct", "coco_t", "custom"],
        help="coco_ct: все люди->CT(0); coco_t: все люди->T(1); custom: ваша обученная модель",
    )
    parser.add_argument("--weights", default=None, help="Путь к весам (по умолчанию yolo26l.pt или models/best.pt)")
    parser.add_argument("--conf", type=float, default=0.28, help="Порог уверенности (ниже = меньше пропусков вдали)")
    parser.add_argument("--imgsz", type=int, default=640, help="Размер входа модели")
    args = parser.parse_args()

    img_dir = Path(args.images_dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"Папка не найдена: {img_dir}")

    if args.weights:
        weights_path = args.weights
    elif args.mode in ("coco_ct", "coco_t"):
        weights_path = "yolo26l.pt"  # Мощная COCO-модель для точной авторазметки
    else:
        weights_path = str(ROOT_DIR / "models" / "best.pt")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(weights_path)

    # Создаём classes.txt для удобного открытия в X-AnyLabeling
    (img_dir / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    print(f"[AutoLabel] Найдено картинок: {len(images)} | Модель: {weights_path} | Режим: {args.mode}")

    coco_only = args.mode in ("coco_ct", "coco_t")
    fixed_cls = 0 if args.mode == "coco_ct" else 1

    labeled_non_empty = 0
    for idx, img_path in enumerate(images, start=1):
        results = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            classes=[0] if coco_only else None,  # 0 в COCO = person
            device=device,
            verbose=False,
        )

        lines = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for (xc, yc, w, h), c in zip(xywhn, cls_ids):
                out_cls = fixed_cls if coco_only else int(c)
                lines.append(f"{out_cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        if lines:
            labeled_non_empty += 1

        # Пишем .txt рядом с картинкой (даже пустой — это важно для Hard Negatives!)
        txt_path = img_path.with_suffix(".txt")
        txt_path.write_text("\n".join(lines), encoding="utf-8")

        if idx % 100 == 0 or idx == len(images):
            print(f"Обработано {idx}/{len(images)} (с объектами: {labeled_non_empty})")

    print(f"[AutoLabel] Готово! Откройте папку '{img_dir}' в X-AnyLabeling для быстрой проверки.")


if __name__ == "__main__":
    main()