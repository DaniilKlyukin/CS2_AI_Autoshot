import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

from src.adapters.detector_yolo import create_yolo_detector
from src.adapters.media_store import crop_center_square, download_video


def _find_ffmpeg() -> Optional[str]:
    # 1. Python-пакет imageio-ffmpeg (сразу в venv, без перезапуска терминала)
    if imageio_ffmpeg is not None:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and Path(exe).exists():
                return str(Path(exe).resolve())
        except Exception:
            pass
    # 2. ffmpeg.exe в корне проекта или bin/
    for candidate in (Path("ffmpeg.exe"), Path("bin/ffmpeg.exe")):
        if candidate.exists():
            return str(candidate.resolve())
    # 3. system PATH
    return shutil.which("ffmpeg")


def _fast_save(frame_bgr: np.ndarray, stem_path: Path, fmt: str, quality: int) -> None:
    fmt = fmt.lower().lstrip(".")
    q = max(50, min(98, int(quality)))
    if fmt in ("jpg", "jpeg"):
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = stem_path.with_suffix(".jpg")
    elif fmt == "webp":
        ok, buf = cv2.imencode(".webp", frame_bgr, [cv2.IMWRITE_WEBP_QUALITY, q])
        out = stem_path.with_suffix(".webp")
    else:
        ok, buf = cv2.imencode(".png", frame_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        out = stem_path.with_suffix(".png")
    if ok:
        out.write_bytes(buf.tobytes())


def _compute_crop_box(w: int, h: int, fov_crop_ratio: float, fixed_crop: Optional[int]) -> Tuple[int, int, int]:
    if fixed_crop is not None:
        size = int(fixed_crop)
    else:
        size = int(round(h * fov_crop_ratio))
        size += size % 2
    size = min(size, w, h)
    x0 = (w - size) // 2
    y0 = (h - size) // 2
    return x0, y0, size


def _run_ffmpeg_reader(
    ffmpeg_bin: str,
    video_path: Path,
    frame_q: "queue.Queue[Optional[np.ndarray]]",
    local_stop: threading.Event,
    stop_event: Optional[threading.Event],
    crop_box: Tuple[int, int, int],
    resize_to: Optional[int],
    interval: float,
    start_sec: float,
    end_t: float,
    min_diff: float,
    keyframes_only: bool,
    stats_lock: threading.Lock,
    stats: dict,
) -> bool:
    """Читает готовые BGR-кропы через FFmpeg pipe. Возвращает True если получен хотя бы 1 кадр."""
    x0, y0, crop_size = crop_box
    out_size = resize_to if resize_to else crop_size
    frame_bytes = out_size * out_size * 3

    vf_parts = []
    if not keyframes_only:
        vf_parts.append(f"fps={1.0 / max(0.1, float(interval)):.5f}")
    vf_parts.append(f"crop={crop_size}:{crop_size}:{x0}:{y0}")
    if out_size != crop_size:
        vf_parts.append(f"scale={out_size}:{out_size}")
    vf = ",".join(vf_parts)

    attempts = [False] if keyframes_only else [True, False]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    got_any = False

    for use_hw in attempts:
        if local_stop.is_set():
            break

        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
        if start_sec > 0:
            cmd += ["-ss", f"{start_sec:.2f}"]
        if end_t > start_sec:
            cmd += ["-t", f"{end_t - start_sec:.2f}"]
        if keyframes_only:
            cmd += ["-skip_frame", "nokey"]
        elif use_hw:
            cmd += ["-hwaccel", "auto"]
        else:
            cmd += ["-threads", "0"]

        cmd += ["-i", str(video_path), "-vf", vf]
        if keyframes_only:
            cmd += ["-fps_mode", "passthrough"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]

        proc = None
        prev_thumb = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=frame_bytes * 4,
                creationflags=creationflags,
            )
            assert proc.stdout is not None

            while not local_stop.is_set():
                if stop_event is not None and stop_event.is_set():
                    local_stop.set()
                    break

                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break

                got_any = True
                crop = np.frombuffer(raw, dtype=np.uint8).reshape((out_size, out_size, 3)).copy()
                with stats_lock:
                    stats["checked"] += 1

                if min_diff > 0:
                    thumb = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
                    if prev_thumb is not None:
                        if float(np.mean(cv2.absdiff(thumb, prev_thumb))) < min_diff:
                            with stats_lock:
                                stats["dup"] += 1
                            continue
                    prev_thumb = thumb

                while not local_stop.is_set():
                    try:
                        frame_q.put(crop, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_event is not None and stop_event.is_set():
                            local_stop.set()
                            break
        except Exception:
            got_any = False
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if got_any:
            break

    return got_any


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
    proxy: str = "",
    use_ffmpeg: bool = True,
    keyframes_only: bool = False,
    num_readers: int = 4,
    stop_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, int, int, bool]:
    source = source.strip()
    if not source:
        raise ValueError("Укажите ссылку на видео или путь к файлу!")

    is_url = source.startswith(("http://", "https://"))
    if is_url:
        video_path = download_video(source, Path("dataset/temp_videos"), on_progress=on_progress, proxy=proxy)
    else:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Файл видео не найден: {video_path}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    proj_root = out_path.parent if out_path.name == "images" else out_path
    labels_dir = (proj_root / "labels") if out_path.name == "images" else out_path
    if auto_label:
        labels_dir.mkdir(parents=True, exist_ok=True)
        (proj_root / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

    custom_det = None
    coco_model = None
    device = 0 if torch.cuda.is_available() else "cpu"
    has_custom_weights = any(Path("models", name).exists() for name in ("best.engine", "best.pt", "best.onnx"))

    if only_with_players or auto_label:
        if has_custom_weights:
            if on_progress:
                on_progress(0, max_frames, "Загрузка вашей модели (GPU DirectML / CUDA)...")
            custom_det = create_yolo_detector(
                weights_path="auto",
                img_size=resize_to or 640,
                conf_threshold=conf,
                iou_threshold=0.45,
            )
        else:
            from ultralytics import YOLO

            if on_progress:
                on_progress(0, max_frames, f"Загрузка yolo26l.pt (device={device})...")
            coco_model = YOLO("yolo26l.pt")

    probe = cv2.VideoCapture(str(video_path))
    if not probe.isOpened():
        raise RuntimeError(f"OpenCV не смог открыть видео: {video_path}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probe.release()

    duration = total_frames / fps if total_frames > 0 else 0.0
    end_t = end_sec if end_sec > 0 else duration
    start_frame = int(max(0.0, float(start_sec)) * fps)
    end_frame = int(end_t * fps) if end_t > 0 else total_frames
    step_frames = max(1, int(round(max(0.1, float(interval)) * fps)))
    span_frames = max(1, end_frame - start_frame)
    total_target_samples = max(1, span_frames // step_frames) if not keyframes_only else max_frames

    ffmpeg_bin = _find_ffmpeg() if use_ffmpeg else None
    crop_box = _compute_crop_box(vid_w, vid_h, fov_crop_ratio, fixed_crop)

    frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=32)
    local_stop = threading.Event()
    stats_lock = threading.Lock()
    stats = {"dup": 0, "checked": 0}
    saved = 0
    skipped_empty = 0
    was_stopped = False

    def push_sentinel():
        while not local_stop.is_set():
            try:
                frame_q.put(None, timeout=0.1)
                break
            except queue.Full:
                continue

    threads = []
    if ffmpeg_bin is not None:
        if on_progress:
            mode_lbl = "FFmpeg (только I-frames)" if keyframes_only else "FFmpeg (аппаратное декодирование)"
            on_progress(0, total_target_samples, f"Старт: {mode_lbl}")

        def ff_worker():
            try:
                _run_ffmpeg_reader(
                    ffmpeg_bin=ffmpeg_bin,
                    video_path=video_path,
                    frame_q=frame_q,
                    local_stop=local_stop,
                    stop_event=stop_event,
                    crop_box=crop_box,
                    resize_to=resize_to,
                    interval=interval,
                    start_sec=start_sec,
                    end_t=end_t,
                    min_diff=min_diff,
                    keyframes_only=keyframes_only,
                    stats_lock=stats_lock,
                    stats=stats,
                )
            finally:
                push_sentinel()

        t = threading.Thread(target=ff_worker, daemon=True)
        t.start()
        threads.append(t)
        decoder_tag = "FFmpeg-KF" if keyframes_only else "FFmpeg"
    else:
        workers = 1 if (end_t - start_sec) < 60 else max(1, min(int(num_readers), 6))
        chunk = max(step_frames, span_frames // workers)
        finished_workers = 0

        def cv_reader_worker(f_start: int, f_end: int):
            nonlocal finished_workers
            cap = cv2.VideoCapture(str(video_path))
            prev_thumb = None
            try:
                if not cap.isOpened():
                    return
                if f_start > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
                cur = f_start
                while cur < f_end and not local_stop.is_set():
                    if stop_event is not None and stop_event.is_set():
                        local_stop.set()
                        break
                    if not cap.grab():
                        break
                    if (cur - f_start) % step_frames == 0:
                        ret, frame = cap.retrieve()
                        if ret and frame is not None:
                            with stats_lock:
                                stats["checked"] += 1
                            crop = crop_center_square(frame, fov_crop_ratio, fixed_crop, resize_to)

                            if min_diff > 0:
                                thumb = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
                                if prev_thumb is not None:
                                    if float(np.mean(cv2.absdiff(thumb, prev_thumb))) < min_diff:
                                        with stats_lock:
                                            stats["dup"] += 1
                                        cur += 1
                                        continue
                                prev_thumb = thumb

                            while not local_stop.is_set():
                                try:
                                    frame_q.put(crop, timeout=0.1)
                                    break
                                except queue.Full:
                                    if stop_event is not None and stop_event.is_set():
                                        local_stop.set()
                                        break
                    cur += 1
            finally:
                cap.release()
                with stats_lock:
                    finished_workers += 1
                    is_last = finished_workers >= workers
                if is_last:
                    push_sentinel()

        for i in range(workers):
            ws = start_frame + i * chunk
            we = end_frame if i == workers - 1 else min(end_frame, ws + chunk)
            if ws >= we:
                with stats_lock:
                    finished_workers += 1
                continue
            t = threading.Thread(target=cv_reader_worker, args=(ws, we), daemon=True)
            t.start()
            threads.append(t)
        decoder_tag = f"OpenCV×{workers}"

    rng = np.random.default_rng(42)
    stem_prefix = video_path.stem[:24]

    try:
        while saved < max_frames:
            if stop_event is not None and stop_event.is_set():
                was_stopped = True
                local_stop.set()
                break

            try:
                crop = frame_q.get(timeout=0.2)
            except queue.Empty:
                if all(not t.is_alive() for t in threads):
                    break
                continue

            if crop is None:
                break

            ch, cw = crop.shape[:2]
            label_lines = []
            has_player = True

            if custom_det is not None:
                dets = custom_det.predict(crop)
                has_player = len(dets) > 0
                if has_player and auto_label:
                    for cls_id, _conf, x1, y1, x2, y2 in dets:
                        xc = min(1.0, max(0.0, ((x1 + x2) / 2.0) / cw))
                        yc = min(1.0, max(0.0, ((y1 + y2) / 2.0) / ch))
                        bw = min(1.0, max(0.0, (x2 - x1) / cw))
                        bh = min(1.0, max(0.0, (y2 - y1) / ch))
                        label_lines.append(f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            elif coco_model is not None:
                results = coco_model.predict(
                    source=crop,
                    imgsz=resize_to or 640,
                    conf=conf,
                    classes=[0],
                    device=device,
                    verbose=False,
                )
                boxes = results[0].boxes
                has_player = boxes is not None and len(boxes) > 0

            if only_with_players and not has_player:
                if rng.random() > neg_ratio:
                    skipped_empty += 1
                    continue

            out_stem = out_path / f"vid_{stem_prefix}_{saved:05d}"
            _fast_save(crop, out_stem, fmt, quality)

            if auto_label and custom_det is not None:
                (labels_dir / f"{out_stem.name}.txt").write_text("\n".join(label_lines), encoding="utf-8")

            saved += 1
            if on_progress and (saved % 2 == 0 or saved == max_frames):
                with stats_lock:
                    chk = stats["checked"]
                    dup = stats["dup"]
                on_progress(
                    min(chk, total_target_samples),
                    total_target_samples,
                    f"[{decoder_tag}] Сохранено: {saved}/{max_frames} | проверено: {chk} | дубли: {dup} | пустых: {skipped_empty}",
                )
    finally:
        local_stop.set()
        for t in threads:
            t.join(timeout=2.0)

    if is_url and not keep_video and video_path.exists():
        try:
            video_path.unlink()
        except Exception:
            pass

    return saved, stats["dup"], skipped_empty, was_stopped
