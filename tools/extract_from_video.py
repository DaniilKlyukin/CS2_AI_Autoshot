import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config


def download_video(url: str, download_dir: Path) -> Path:
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("Для скачивания по ссылке установите: pip install yt-dlp")

    download_dir.mkdir(parents=True, exist_ok=True)
    # Берём только видеопоток H.264 (avc) до 1440p — OpenCV читает его нативно без FFmpeg
    ydl_opts = {
        "format": (
            "bestvideo[height<=1440][ext=mp4][vcodec^=avc]/"
            "bestvideo[height<=1440][ext=mp4]/"
            "best[height<=1440][ext=mp4]/best"
        ),
        "outtmpl": str(download_dir / "yt_%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
        print(f"[Video] Скачано: {path}")
        return path


def crop_center_square(
    frame_bgr: np.ndarray,
    fov_crop_ratio: float,
    fixed_crop: Optional[int],
    resize_to: Optional[int],
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if fixed_crop is not None:
        size = int(fixed_crop)
    else:
        size = int(round(h * fov_crop_ratio))
        size += size % 2
    size = min(size, w, h)

    x0 = (w - size) // 2
    y0 = (h - size) // 2
    crop = frame_bgr[y0 : y0 + size, x0 : x0 + size]

    if resize_to and crop.shape[0] != resize_to:
        crop = cv2.resize(crop, (resize_to, resize_to), interpolation=cv2.INTER_LINEAR)
    return crop


def save_compact(frame_bgr: np.ndarray, stem_path: Path, fmt: str, quality: int) -> Path:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    fmt = fmt.lower().lstrip(".")
    q = max(50, min(98, int(quality)))

    if fmt in ("jpg", "jpeg"):
        out = stem_path.with_suffix(".jpg")
        img.save(out, format="JPEG", quality=q, optimize=True)
    elif fmt == "webp":
        out = stem_path.with_suffix(".webp")
        img.save(out, format="WEBP", quality=q, method=4)
    else:
        out = stem_path.with_suffix(".png")
        img.save(out, format="PNG", compress_level=6)
    return out


def main():
    cfg = load_config(str(ROOT_DIR / "config.yaml"))

    parser = argparse.ArgumentParser(description="Извлечение обучающих кадров из видео или YouTube-ссылки")
    parser.add_argument("--source", required=True, help="Путь к локальному видео или ссылка (YouTube и др.)")
    parser.add_argument("--out_dir", default="dataset/raw_session/mixed", help="Куда сохранять кадры")
    parser.add_argument("--interval", type=float, default=1.0, help="Шаг выборки кадров в секундах (по умолчанию 1.0)")
    parser.add_argument("--start", type=float, default=0.0, help="С какой секунды начать")
    parser.add_argument("--end", type=float, default=0.0, help="На какой секунде закончить (0 = до конца)")
    parser.add_argument("--max_frames", type=int, default=500, help="Максимум сохранённых кадров")
    parser.add_argument("--min_diff", type=float, default=8.0, help="Фильтр дубликатов (0 = отключить)")
    parser.add_argument("--fixed_crop", type=int, default=None, help="Фикс. размер кропа (иначе по fov_crop_ratio)")
    parser.add_argument("--no_resize", action="store_true", help="Не ресайзить кроп к img_size из config.yaml")
    parser.add_argument("--only_with_players", action="store_true", help="Сохранять в основном кадры, где найдены игроки")
    parser.add_argument("--neg_ratio", type=float, default=0.10, help="Доля пустых кадров (Hard Negatives) при --only_with_players")
    parser.add_argument("--weights", default=None, help="Веса фильтра/разметки (по умолчанию yolo26l.pt или models/best.pt)")
    parser.add_argument("--auto_label", action="store_true", help="Сразу писать .txt (имеет смысл с вашей обученной моделью CT/T)")
    parser.add_argument("--conf", type=float, default=0.28, help="Порог уверенности детектора")
    parser.add_argument("--format", default=cfg.recorder.image_format, choices=["jpg", "webp", "png"])
    parser.add_argument("--quality", type=int, default=cfg.recorder.image_quality)
    parser.add_argument("--keep_video", action="store_true", help="Не удалять скачанное видео после обработки")
    args = parser.parse_args()

    is_url = args.source.startswith(("http://", "https://"))
    if is_url:
        video_path = download_video(args.source, ROOT_DIR / "dataset" / "temp_videos")
    else:
        video_path = Path(args.source)
        if not video_path.exists():
            raise FileNotFoundError(f"Видео не найдено: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.auto_label:
        (out_dir / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    # Загружаем детектор только если включён фильтр игроков или авторазметка
    model = None
    is_coco = False
    device = 0 if torch.cuda.is_available() else "cpu"
    if args.only_with_players or args.auto_label:
        from ultralytics import YOLO

        if args.weights:
            weights_path = args.weights
            is_coco = Path(weights_path).name.startswith("yolo") and "best" not in Path(weights_path).name
        elif args.auto_label and (ROOT_DIR / "models" / "best.pt").exists():
            weights_path = str(ROOT_DIR / "models" / "best.pt")
            is_coco = False
        else:
            weights_path = "yolo26l.pt"
            is_coco = True

        print(f"[Video] Фильтр/разметка: {weights_path} (COCO={is_coco}, device={device})")
        model = YOLO(weights_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV не смог открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if total_frames > 0 else 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end_sec = args.end if args.end > 0 else duration
    resize_to = None if args.no_resize else cfg.model.img_size

    print(
        f"[Video] Разрешение: {w}x{h} | FPS: {fps:.1f} | Длительность: {duration:.0f}с | "
        f"Интервал: {args.interval}с | Окно: {args.start:.0f}..{end_sec:.0f}с"
    )

    t = args.start
    prev_thumb = None
    saved = 0
    checked = 0
    skipped_dup = 0
    skipped_empty = 0
    rng = np.random.default_rng(42)
    stem_prefix = video_path.stem[:24]

    try:
        while t < end_sec and saved < args.max_frames:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            checked += 1
            t += args.interval

            crop = crop_center_square(frame, cfg.capture.fov_crop_ratio, args.fixed_crop, resize_to)

            # Фильтр статичных/повторяющихся кадров
            if args.min_diff > 0:
                thumb = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
                if prev_thumb is not None:
                    diff = float(np.mean(cv2.absdiff(thumb, prev_thumb)))
                    if diff < args.min_diff:
                        skipped_dup += 1
                        continue
                prev_thumb = thumb

            label_lines = []
            has_player = True
            if model is not None:
                results = model.predict(
                    source=crop,
                    imgsz=cfg.model.img_size,
                    conf=args.conf,
                    classes=[0] if is_coco else None,
                    device=device,
                    verbose=False,
                )
                boxes = results[0].boxes
                has_player = boxes is not None and len(boxes) > 0

                if has_player and args.auto_label and not is_coco:
                    xywhn = boxes.xywhn.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    for (xc, yc, bw, bh), c in zip(xywhn, cls_ids):
                        label_lines.append(f"{int(c)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                if args.only_with_players and not has_player:
                    if rng.random() > args.neg_ratio:
                        skipped_empty += 1
                        continue

            out_stem = out_dir / f"vid_{stem_prefix}_{saved:05d}"
            save_compact(crop, out_stem, args.format, args.quality)

            if args.auto_label and not is_coco:
                out_stem.with_suffix(".txt").write_text("\n".join(label_lines), encoding="utf-8")

            saved += 1
            if saved % 25 == 0:
                print(
                    f"Сохранено: {saved}/{args.max_frames} (проверено: {checked}, "
                    f"дублей: {skipped_dup}, пустых: {skipped_empty})"
                )
    finally:
        cap.release()

    if is_url and not args.keep_video and video_path.exists():
        try:
            video_path.unlink()
            print(f"[Video] Временный файл удалён: {video_path}")
        except Exception:
            pass

    print(
        f"[Video] Готово! Сохранено {saved} кадров в '{out_dir}' "
        f"(дубли: {skipped_dup}, пропущено пустых: {skipped_empty})"
    )


if __name__ == "__main__":
    main()
