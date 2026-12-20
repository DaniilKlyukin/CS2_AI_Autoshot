import datetime
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import keyboard
import mouse
import pygame as pg

from src.capture import ScreenCapture
from src.config import AppConfig
from src.detector import Detection, PlayerDetector


RECORD_MODES = {
    "ct": "ct_only",
    "t": "t_only",
    "mixed": "mixed",
}


def _save_image_compact(img, stem_path: Path, fmt: str = "jpg", quality: int = 92) -> Path:
    fmt = fmt.lower().lstrip(".")
    q = max(50, min(98, int(quality)))
    if fmt in ("jpg", "jpeg"):
        out_path = stem_path.with_suffix(".jpg")
        img.save(out_path, format="JPEG", quality=q, optimize=True)
    elif fmt == "webp":
        out_path = stem_path.with_suffix(".webp")
        img.save(out_path, format="WEBP", quality=q, method=4)
    else:
        out_path = stem_path.with_suffix(".png")
        img.save(out_path, format="PNG", compress_level=6)
    return out_path


@dataclass
class EngineStatus:
    auto_check: bool
    enemy_class: int
    show_predictions: bool
    show_boxes: bool
    detections: List[Detection]
    recording: bool
    record_mode: str
    recorded_count: int
    hud_visible: bool
    panel_visible: bool
    model_loaded: bool
    model_info: str
    latency_ms: float
    crop_size: int
    radar_visible: bool
    aim_zone: str
    stop_on_move: bool


class SoundBank:
    def __init__(self, sounds_dir: str):
        pg.mixer.init()
        self.sounds: Dict[str, Optional[pg.mixer.Sound]] = {}
        files = {
            "start": "program_start.mp3",
            "shot": "screen_shot.mp3",
            "on": "ON.wav",
            "off": "OFF.wav",
            "t": "terrorist.mp3",
            "ct": "counter_terrorist.mp3",
        }
        base = Path(sounds_dir)
        for key, filename in files.items():
            path = base / filename
            if path.exists():
                self.sounds[key] = pg.mixer.Sound(str(path))
            else:
                self.sounds[key] = None

    def play(self, key: str):
        snd = self.sounds.get(key)
        if snd is not None:
            try:
                snd.play()
            except Exception:
                pass


class AutoshotController:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._lock = threading.Lock()

        self.capture = ScreenCapture(
            fov_crop_ratio=cfg.capture.fov_crop_ratio,
            fixed_crop_size=cfg.capture.fixed_crop_size,
            use_dxcam=cfg.capture.use_dxcam,
        )

        self.raw_captures_dir = Path(cfg.capture.raw_captures_dir)
        self.raw_captures_dir.mkdir(parents=True, exist_ok=True)

        self.record_base_dir = Path(cfg.recorder.output_dir)
        for sub in RECORD_MODES.values():
            (self.record_base_dir / sub).mkdir(parents=True, exist_ok=True)

        self.sounds = SoundBank(cfg.autoshot.sounds_dir)

        self.detector: Optional[PlayerDetector] = None
        self.model_info = "Не загружена"
        self.reload_detector()

        # Состояние
        self.auto_check = False
        self.show_predictions = False
        self.show_boxes = False
        self.enemy_class = cfg.autoshot.default_enemy_class
        self.recording = False
        self.record_mode = cfg.recorder.mode if cfg.recorder.mode in RECORD_MODES else "ct"
        self.recorded_count = 0
        self.hud_visible = cfg.ui.hud_visible
        self.panel_visible = True
        self.latency_ms = 0.0
        self.radar_visible = cfg.sound_radar.enabled
        self.last_detections: List[Detection] = []

        # Флаг для отключения хоткеев на момент переназначения клавиш в UI
        self.is_binding_hotkey = False
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def reload_detector(self) -> bool:
        try:
            det = PlayerDetector(
                weights_path=self.cfg.model.weights_path,
                img_size=self.cfg.model.img_size,
                conf_threshold=self.cfg.model.conf_threshold,
                iou_threshold=self.cfg.model.iou_threshold,
            )
            with self._lock:
                self.detector = det
                if det.ort_session is not None:
                    prov = det.ort_session.get_providers()[0].replace("ExecutionProvider", "")
                    self.model_info = f"{det.weights_path.name} ({prov})"
                else:
                    dev = "CUDA FP16" if det.has_cuda else "CPU"
                    self.model_info = f"{det.weights_path.name} ({dev})"
            return True
        except FileNotFoundError:
            with self._lock:
                self.detector = None
                self.model_info = "Нет весов (только сбор/разметка)"
            return False
        except Exception as exc:
            with self._lock:
                self.detector = None
                self.model_info = f"Ошибка: {exc}"
            return False

    def get_status(self) -> EngineStatus:
        with self._lock:
            return EngineStatus(
                auto_check=self.auto_check,
                enemy_class=self.enemy_class,
                show_predictions=self.show_predictions,
                show_boxes=self.show_boxes,
                detections=list(self.last_detections),
                recording=self.recording,
                record_mode=self.record_mode,
                recorded_count=self.recorded_count,
                hud_visible=self.hud_visible,
                panel_visible=self.panel_visible,
                model_loaded=self.detector is not None,
                model_info=self.model_info,
                latency_ms=self.latency_ms,
                crop_size=self.capture.crop_size,
                radar_visible=self.radar_visible,
                aim_zone=self.cfg.autoshot.aim_zone,
                stop_on_move=self.cfg.autoshot.stop_on_move,
            )

    def toggle_autoshot(self):
        with self._lock:
            self.auto_check = not self.auto_check
            state = self.auto_check
        self.sounds.play("on" if state else "off")

    def switch_enemy(self):
        with self._lock:
            self.enemy_class = 1 if self.enemy_class == 0 else 0
            ec = self.enemy_class
        self.sounds.play("t" if ec == 1 else "ct")

    def toggle_debug(self):
        with self._lock:
            self.show_predictions = not self.show_predictions
            state = self.show_predictions
        self.sounds.play("on" if state else "off")

    def toggle_boxes(self):
        with self._lock:
            self.show_boxes = not self.show_boxes
            if not self.show_boxes:
                self.last_detections = []
            state = self.show_boxes
        self.sounds.play("on" if state else "off")

    def toggle_hud(self):
        with self._lock:
            self.hud_visible = not self.hud_visible

    def toggle_panel(self):
        with self._lock:
            self.panel_visible = not self.panel_visible

    def toggle_radar(self):
        with self._lock:
            self.radar_visible = not self.radar_visible

    def toggle_recording(self):
        with self._lock:
            self.recording = not self.recording
            state = self.recording
        self.sounds.play("on" if state else "off")

    def switch_record_mode(self):
        modes = list(RECORD_MODES.keys())
        with self._lock:
            idx = modes.index(self.record_mode) if self.record_mode in modes else 0
            self.record_mode = modes[(idx + 1) % len(modes)]

    def take_manual_screenshot(self):
        self.sounds.play("shot")
        img = self.capture.grab_pil_rgb()
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        with self._lock:
            rec_mode = self.record_mode
        folder = self.record_base_dir / RECORD_MODES[rec_mode]
        stem = folder / f"{rec_mode}_{ts}"
        _save_image_compact(
            img,
            stem,
            fmt=self.cfg.recorder.image_format,
            quality=self.cfg.recorder.image_quality,
        )
        with self._lock:
            self.recorded_count += 1

    def _safe_pressed(self, hotkey: str) -> bool:
        if not hotkey or self.is_binding_hotkey:
            return False
        try:
            return keyboard.is_pressed(hotkey)
        except Exception:
            return False

    def _is_moving(self) -> bool:
        return any(self._safe_pressed(k) for k in ("w", "a", "s", "d"))

    def is_crosshair_on_enemy(self, detections: List[Detection], enemy_class: int) -> bool:
        cx = self.capture.crop_size / 2.0
        cy = self.capture.crop_size / 2.0
        zone = self.cfg.autoshot.aim_zone

        for cls_id, _conf, x1, y1, x2, y2 in detections:
            if cls_id != enemy_class:
                continue

            w = x2 - x1
            h = y2 - y1
            is_large = w >= self.cfg.autoshot.min_width_for_shrink

            if zone == "head":
                pad_x = w * max(self.cfg.autoshot.hitbox_shrink_x, 0.22) if is_large else w * 0.10
                top_y = y1 + h * 0.02
                bot_y = y1 + h * (0.28 if is_large else 0.35)
            elif zone == "torso":
                pad_x = w * self.cfg.autoshot.hitbox_shrink_x if is_large else 0.0
                top_y = y1 + h * 0.03
                bot_y = y1 + h * 0.65
            else:
                pad_x = w * self.cfg.autoshot.hitbox_shrink_x if is_large else 0.0
                pad_y = h * self.cfg.autoshot.hitbox_shrink_y if is_large else 0.0
                top_y = y1 + pad_y
                bot_y = y2 - pad_y

            if (x1 + pad_x) <= cx <= (x2 - pad_x) and top_y <= cy <= bot_y:
                return True
        return False

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def _loop(self):
        self.sounds.play("start")
        key_time_last = time.perf_counter()
        shoot_time_last = 0.0
        record_time_last = 0.0
        debug_window_open = False
        hit_streak = 0
        shot_key_was_down = False
        shot_last_time = 0.0

        try:
            while self._running:
                now = time.perf_counter()
                hk = self.cfg.hotkeys

                can_press_key = (now - key_time_last) >= self.cfg.autoshot.key_press_delay
                can_shoot = (now - shoot_time_last) >= self.cfg.autoshot.shoot_cooldown

                # 1 нажатие = ровно 1 снимок (не спамит, если удерживать кнопку)
                shot_key_down = self._safe_pressed(hk.screenshot)
                if shot_key_down and not shot_key_was_down and (now - shot_last_time) >= 0.10:
                    shot_last_time = now
                    self.take_manual_screenshot()
                shot_key_was_down = shot_key_down

                if can_press_key:
                    if self._safe_pressed(hk.toggle_autoshot):
                        key_time_last = now
                        self.toggle_autoshot()
                    elif self._safe_pressed(hk.switch_enemy):
                        key_time_last = now
                        self.switch_enemy()
                    elif self._safe_pressed(hk.toggle_debug):
                        key_time_last = now
                        self.toggle_boxes()
                    elif self._safe_pressed(hk.toggle_hud):
                        key_time_last = now
                        self.toggle_hud()
                    elif self._safe_pressed(hk.toggle_panel):
                        key_time_last = now
                        self.toggle_panel()
                    elif self._safe_pressed(hk.toggle_record):
                        key_time_last = now
                        self.toggle_recording()
                    elif self._safe_pressed(hk.switch_record_mode):
                        key_time_last = now
                        self.switch_record_mode()
                    elif self._safe_pressed(hk.toggle_radar):
                        key_time_last = now
                        self.toggle_radar()

                with self._lock:
                    auto = self.auto_check
                    show_dbg = self.show_predictions
                    show_bx = self.show_boxes
                    enemy_cls = self.enemy_class
                    det = self.detector
                    is_rec = self.recording
                    rec_mode = self.record_mode

                # Автосбор кадров для датасета
                if is_rec and (now - record_time_last) >= self.cfg.recorder.interval_sec:
                    record_time_last = now
                    img = self.capture.grab_pil_rgb()
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    folder = self.record_base_dir / RECORD_MODES[rec_mode]
                    _save_image_compact(
                        img,
                        folder / f"{rec_mode}_{ts}",
                        fmt=self.cfg.recorder.image_format,
                        quality=self.cfg.recorder.image_quality,
                    )
                    with self._lock:
                        self.recorded_count += 1

                # Детекция и выстрел
                trigger_active = auto or self._safe_pressed(hk.hold_trigger)
                need_infer = trigger_active or show_bx or show_dbg

                if need_infer and det is not None:
                    det.conf_threshold = self.cfg.model.conf_threshold
                    t0 = time.perf_counter()
                    frame_bgr = self.capture.grab_bgr()
                    detections = det.predict(frame_bgr)
                    lat = (time.perf_counter() - t0) * 1000.0

                    with self._lock:
                        self.latency_ms = lat
                        self.last_detections = detections if show_bx else []

                    if show_dbg:
                        vis = det.draw_debug(frame_bgr, detections, enemy_cls, lat)
                        cv2.imshow("CS2 YOLO Debug", vis)
                        cv2.waitKey(1)
                        debug_window_open = True
                    elif debug_window_open:
                        cv2.destroyAllWindows()
                        debug_window_open = False

                    # Стреляем ТОЛЬКО если активен AutoShot или зажат F4
                    if trigger_active:
                        if self.is_crosshair_on_enemy(detections, enemy_cls):
                            hit_streak += 1
                        else:
                            hit_streak = 0

                        req_frames = max(1, int(self.cfg.autoshot.confirm_frames))
                        moving_blocked = self.cfg.autoshot.stop_on_move and self._is_moving()

                        if hit_streak >= req_frames and can_shoot and not moving_blocked:
                            mouse.click("left")
                            shoot_time_last = time.perf_counter()
                            hit_streak = 0
                    else:
                        hit_streak = 0
                else:
                    with self._lock:
                        if self.last_detections:
                            self.last_detections = []
                    hit_streak = 0
                    if not show_dbg and debug_window_open:
                        cv2.destroyAllWindows()
                        debug_window_open = False
                    elif show_dbg and det is None:
                        # Показываем хотя бы чистый кроп с прицелом, если модели ещё нет
                        frame_bgr = self.capture.grab_bgr()
                        h, w = frame_bgr.shape[:2]
                        cv2.drawMarker(frame_bgr, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
                        cv2.putText(frame_bgr, "NO MODEL", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        cv2.imshow("CS2 YOLO Debug", frame_bgr)
                        cv2.waitKey(1)
                        debug_window_open = True
                    time.sleep(0.005)
        finally:
            if debug_window_open:
                cv2.destroyAllWindows()