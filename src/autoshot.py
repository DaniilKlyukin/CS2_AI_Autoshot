import datetime
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import keyboard
import mouse
import pygame as pg

from src.capture import ScreenCapture
from src.config import AutoshotConfig
from src.detector import Detection, PlayerDetector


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
                print(f"[Sounds] Предупреждение: не найден файл {path}")
                self.sounds[key] = None

    def play(self, key: str):
        snd = self.sounds.get(key)
        if snd is not None:
            snd.play()


class AutoshotController:
    def __init__(
        self,
        capture: ScreenCapture,
        detector: PlayerDetector,
        cfg: AutoshotConfig,
        raw_captures_dir: str,
    ):
        self.capture = capture
        self.detector = detector
        self.cfg = cfg
        self.raw_captures_dir = Path(raw_captures_dir)
        self.raw_captures_dir.mkdir(parents=True, exist_ok=True)

        self.sounds = SoundBank(cfg.sounds_dir)
        self.auto_check = False
        self.show_predictions = False
        self.enemy_class = cfg.default_enemy_class  # 0 - CT, 1 - T

    def is_crosshair_on_enemy(self, detections: List[Detection]) -> bool:
        cx = self.capture.crop_size / 2.0
        cy = self.capture.crop_size / 2.0

        for cls_id, _conf, x1, y1, x2, y2 in detections:
            if cls_id != self.enemy_class:
                continue

            w = x2 - x1
            h = y2 - y1

            if w >= self.cfg.min_width_for_shrink:
                pad_x = w * self.cfg.hitbox_shrink_x
                pad_y = h * self.cfg.hitbox_shrink_y
            else:
                pad_x = 0.0
                pad_y = 0.0

            if (x1 + pad_x) <= cx <= (x2 - pad_x) and (y1 + pad_y) <= cy <= (y2 - pad_y):
                return True

        return False

    def _process_frame(self, can_shoot: bool) -> bool:
        t0 = time.perf_counter()
        frame_bgr = self.capture.grab_bgr()
        detections = self.detector.predict(frame_bgr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        need_shoot = self.is_crosshair_on_enemy(detections)

        if self.show_predictions:
            vis = self.detector.draw_debug(frame_bgr, detections, self.enemy_class, latency_ms)
            cv2.imshow("CS2 YOLO Debug", vis)
            cv2.waitKey(1)

        if need_shoot and can_shoot:
            mouse.click("left")
            return True

        return False

    def run(self):
        print("[Autoshot] Запущен! Горячие клавиши: F1-скрин, F2-авто, F3-сторона, F4-удерживать, F5-дебаг")
        self.sounds.play("start")

        key_time_last = time.perf_counter()
        shoot_time_last = 0.0

        try:
            while True:
                now = time.perf_counter()
                can_press_key = (now - key_time_last) >= self.cfg.key_press_delay
                can_shoot = (now - shoot_time_last) >= self.cfg.shoot_cooldown

                if keyboard.is_pressed("F1") and can_press_key:
                    key_time_last = now
                    self.sounds.play("shot")
                    img = self.capture.grab_pil_rgb()
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    out_path = self.raw_captures_dir / f"crop_{ts}.png"
                    img.save(out_path)
                    print(f"[Capture] Сохранён скриншот: {out_path}")

                elif keyboard.is_pressed("F2") and can_press_key:
                    key_time_last = now
                    self.auto_check = not self.auto_check
                    print(f"[Autoshot] Auto shot {'ON' if self.auto_check else 'OFF'}")
                    self.sounds.play("on" if self.auto_check else "off")

                elif keyboard.is_pressed("F3") and can_press_key:
                    key_time_last = now
                    if self.enemy_class == 0:
                        self.enemy_class = 1
                        print("[Autoshot] Цель: T")
                        self.sounds.play("t")
                    else:
                        self.enemy_class = 0
                        print("[Autoshot] Цель: CT")
                        self.sounds.play("ct")

                elif keyboard.is_pressed("F5") and can_press_key:
                    key_time_last = now
                    self.show_predictions = not self.show_predictions
                    print(f"[Autoshot] Debug window {'ON' if self.show_predictions else 'OFF'}")
                    self.sounds.play("on" if self.show_predictions else "off")
                    if not self.show_predictions:
                        cv2.destroyAllWindows()

                if self.auto_check or keyboard.is_pressed("F4"):
                    if self._process_frame(can_shoot):
                        shoot_time_last = time.perf_counter()
                else:
                    time.sleep(0.005)
        finally:
            cv2.destroyAllWindows()