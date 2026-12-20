import threading
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def download_video(
    url: str,
    download_dir: Path,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Path:
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("Для скачивания по ссылке установите библиотеку:\npip install yt-dlp")

    download_dir.mkdir(parents=True, exist_ok=True)
    if on_progress:
        on_progress(0, 100, "Подключение к видео и скачивание...")

    def hook(d):
        if on_progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if total > 0:
                pct = int(done / total * 100)
                on_progress(pct, 100, f"Скачивание видео: {pct}%")

    ydl_opts = {
        "format": (
            "bestvideo[height<=1440][ext=mp4][vcodec^=avc]/"
            "bestvideo[height<=1440][ext=mp4]/"
            "best[height<=1440][ext=mp4]/best"
        ),
        "outtmpl": str(download_dir / "yt_%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info))


def _crop_center_square(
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
    crop = frame_bgr[y0:y0 + size, x0:x0 + size]

    if resize_to and crop.shape[0] != resize_to:
        crop = cv2.resize(crop, (resize_to, resize_to), interpolation=cv2.INTER_LINEAR)
    return crop


def _save_compact(frame_bgr: np.ndarray, stem_path: Path, fmt: str, quality: int) -> Path:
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


def run_extract_from_video(
    source: str,
    out_dir: str,
    fov_crop_ratio: float = 0.4444,
    fixed_crop: Optional[int] = None,
    resize_to: Optional[int] = 640,
    interval: float = 1.0,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    max_frames: int = 400,
    min_diff: float = 8.0,
    only_with_players: bool = True,
    neg_ratio: float = 0.10,
    auto_label: bool = False,
    conf: float = 0.28,
    fmt: str = "jpg",
    quality: int = 92,
    keep_video: bool = False,
    stop_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, int, int, bool]:
    """
    Извлекает кадры из локального видео или ссылки.
    Возвращает: (saved, skipped_dup, skipped_empty, was_stopped).
    """
    source = source.strip()
    if not source:
        raise ValueError("Укажите ссылку на видео или путь к файлу!")

    is_url = source.startswith(("http://", "https://"))
    if is_url:
        video_path = download_video(source, Path("dataset/temp_videos"), on_progress=on_progress)
    else:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Файл видео не найден: {video_path}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if auto_label:
        (out_path / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    model = None
    is_coco = False
    device = 0 if torch.cuda.is_available() else "cpu"
    best_pt = Path("models/best.pt")

    if only_with_players or auto_label:
        from ultralytics import YOLO

        if auto_label and best_pt.exists():
            weights_path = str(best_pt)
            is_coco = False
        else:
            weights_path = "yolo26l.pt"
            is_coco = True

        if on_progress:
            on_progress(0, max_frames, f"Загрузка фильтра {Path(weights_path).name}...")
        model = YOLO(weights_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV не смог открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if total_frames > 0 else 0.0
    end_t = end_sec if end_sec > 0 else duration

    t = max(0.0, float(start_sec))
    step = max(0.1, float(interval))
    prev_thumb = None
    saved = 0
    checked = 0
    skipped_dup = 0
    skipped_empty = 0
    was_stopped = False
    rng = np.random.default_rng(42)
    stem_prefix = video_path.stem[:24]

    try:
        while t < end_t and saved < max_frames:
            if stop_event is not None and stop_event.is_set():
                was_stopped = True
                break

            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            checked += 1
            t += step

            crop = _crop_center_square(frame, fov_crop_ratio, fixed_crop, resize_to)

            if min_diff > 0:
                thumb = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
                if prev_thumb is not None:
                    diff = float(np.mean(cv2.absdiff(thumb, prev_thumb)))
                    if diff < min_diff:
                        skipped_dup += 1
                        continue
                prev_thumb = thumb

            label_lines = []
            if model is not None:
                results = model.predict(
                    source=crop,
                    imgsz=resize_to or 640,
                    conf=conf,
                    classes=[0] if is_coco else None,
                    device=device,
                    verbose=False,
                )
                boxes = results[0].boxes
                has_player = boxes is not None and len(boxes) > 0

                if has_player and auto_label and not is_coco:
                    xywhn = boxes.xywhn.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    for (xc, yc, bw, bh), c in zip(xywhn, cls_ids):
                        label_lines.append(f"{int(c)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                if only_with_players and not has_player:
                    if rng.random() > neg_ratio:
                        skipped_empty += 1
                        continue

            out_stem = out_path / f"vid_{stem_prefix}_{saved:05d}"
            _save_compact(crop, out_stem, fmt, quality)

            if auto_label and not is_coco:
                out_stem.with_suffix(".txt").write_text("\n".join(label_lines), encoding="utf-8")

            saved += 1
            if on_progress and (saved % 2 == 0 or saved == max_frames):
                on_progress(
                    saved,
                    max_frames,
                    f"Сохранено: {saved}/{max_frames} | сек: {t:.0f}/{end_t:.0f} | дубли: {skipped_dup} | пустых: {skipped_empty}",
                )
    finally:
        cap.release()

    if is_url and not keep_video and video_path.exists():
        try:
            video_path.unlink()
        except Exception:
            pass

    return saved, skipped_dup, skipped_empty, was_stopped
