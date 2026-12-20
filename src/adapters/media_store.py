import threading
from pathlib import Path
from typing import Callable, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

from src.domain.ports import ImageStorePort


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class MediaStore(ImageStorePort):
    def save_compact(self, image, stem_path: str, fmt: str = "jpg", quality: int = 92) -> str:
        return save_compact(image, stem_path, fmt=fmt, quality=quality)


def save_compact(img, stem_path: str, fmt: str = "jpg", quality: int = 92) -> str:
    fmt = fmt.lower().lstrip(".")
    q = max(50, min(98, int(quality)))
    stem = Path(stem_path)
    if fmt in ("jpg", "jpeg"):
        out_path = stem.with_suffix(".jpg")
        img.save(out_path, format="JPEG", quality=q, optimize=True)
    elif fmt == "webp":
        out_path = stem.with_suffix(".webp")
        img.save(out_path, format="WEBP", quality=q, method=4)
    else:
        out_path = stem.with_suffix(".png")
        img.save(out_path, format="PNG", compress_level=6)
    return str(out_path)


def save_compact_bgr(frame_bgr: np.ndarray, stem_path: str, fmt: str = "jpg", quality: int = 92) -> str:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    return save_compact(img, stem_path, fmt=fmt, quality=quality)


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
    crop = frame_bgr[y0:y0 + size, x0:x0 + size]

    if resize_to and crop.shape[0] != resize_to:
        crop = cv2.resize(crop, (resize_to, resize_to), interpolation=cv2.INTER_LINEAR)
    return crop
