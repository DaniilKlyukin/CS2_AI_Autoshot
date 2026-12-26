import datetime
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from src.domain.models import Detection, EngineStatus, RECORD_MODES
from src.domain.ports import (
    DebugViewPort,
    DetectorPort,
    ImageStorePort,
    InputPort,
    MouseDeltaPort,
    ScreenGrabberPort,
    SoundPort,
)
from src.domain.focusing import FocusController, compensate_detections
from src.domain.tracking import BoxTracker, Track
from src.domain.targeting import is_center_on_target


class AssistService:
    def __init__(
        self,
        cfg,
        grabber: ScreenGrabberPort,
        detector_factory,
        input_port: InputPort,
        sound_port: SoundPort,
        debug_view: DebugViewPort,
        image_store: ImageStorePort,
        mouse_tracker: Optional[MouseDeltaPort] = None,
    ):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.grabber = grabber
        self.detector_factory = detector_factory
        self.input_port = input_port
        self.sound_port = sound_port
        self.debug_view = debug_view
        self.image_store = image_store
        self._mouse_tracker = mouse_tracker

        self.raw_captures_dir = Path(cfg.capture.raw_captures_dir)
        self.raw_captures_dir.mkdir(parents=True, exist_ok=True)

        self.record_base_dir = Path(cfg.recorder.output_dir)
        for sub in RECORD_MODES.values():
            (self.record_base_dir / sub / "images").mkdir(parents=True, exist_ok=True)
            (self.record_base_dir / sub / "labels").mkdir(parents=True, exist_ok=True)
            (self.record_base_dir / sub / "classes.txt").write_text("CT\nT\n", encoding="utf-8")

        self._detector = None
        self.model_info = "Не загружена"
        self.reload_detector()

        self.auto_check = False
        self.show_predictions = False
        self.show_boxes = False
        self.target_class = cfg.autoshot.default_target_class
        self.aim_enabled = bool(getattr(cfg, "aim", None) and cfg.aim.enabled)
        self.recording = False
        self.record_mode = cfg.recorder.mode if cfg.recorder.mode in RECORD_MODES else "ct"
        self.recorded_count = 0
        self.hud_visible = cfg.ui.hud_visible
        self.panel_visible = True
        self.latency_ms = 0.0
        self.radar_visible = cfg.sound_radar.enabled
        self.last_detections: List[Detection] = []
        self._tracker = BoxTracker(
            iou_threshold=0.35,
            alpha_pos=0.55,
            alpha_size=0.35,
            max_age=6,
            min_hits=2,
            create_threshold=0.50,
            keep_threshold=0.35,
        )
        self._aim = FocusController(cfg.aim)
        self._last_frame_ts = time.perf_counter()
        self._last_tracks: List[Track] = []

        self._running = False
        self._thread: Optional[threading.Thread] = None

    def set_tracker_alpha_pos(self, value: float) -> None:
        self._tracker.alpha_pos = float(value)

    def reload_detector(self) -> bool:
        try:
            det = self.detector_factory()
            with self._lock:
                self._detector = det
                if getattr(det, "ort_session", None) is not None:
                    prov = det.ort_session.get_providers()[0].replace("ExecutionProvider", "")
                    self.model_info = f"{det.weights_path.name} ({prov})"
                else:
                    dev = "CUDA FP16" if det.has_cuda else "CPU"
                    self.model_info = f"{det.weights_path.name} ({dev})"
            return True
        except FileNotFoundError:
            with self._lock:
                self._detector = None
                self.model_info = "Нет весов (только сбор/разметка)"
            return False
        except Exception as exc:
            with self._lock:
                self._detector = None
                self.model_info = f"Ошибка: {exc}"
            return False

    def get_status(self) -> EngineStatus:
        with self._lock:
            return EngineStatus(
                auto_check=self.auto_check,
                target_class=self.target_class,
                show_predictions=self.show_predictions,
                show_boxes=self.show_boxes,
                detections=list(self.last_detections),
                tracks=list(getattr(self, "_last_tracks", [])),
                recording=self.recording,
                record_mode=self.record_mode,
                recorded_count=self.recorded_count,
                trigger_held=self.input_port.is_pressed(self.cfg.hotkeys.hold_activate),
                hud_visible=self.hud_visible,
                panel_visible=self.panel_visible,
                model_loaded=self._detector is not None,
                model_info=self.model_info,
                latency_ms=self.latency_ms,
                crop_size=self.grabber.crop_size,
                radar_visible=self.radar_visible,
                focus_zone=self.cfg.autoshot.focus_zone,
                stop_on_move=self.cfg.autoshot.stop_on_move,
                aim_enabled=self.aim_enabled,
            )

    def toggle_assist(self):
        with self._lock:
            self.auto_check = not self.auto_check
            state = self.auto_check
        self.sound_port.play("on" if state else "off")

    def toggle_aim(self):
        with self._lock:
            self.aim_enabled = not self.aim_enabled
            state = self.aim_enabled
            if getattr(self.cfg, "aim", None) is not None:
                self.cfg.aim.enabled = state
        self.sound_port.play("on" if state else "off")

    def switch_enemy(self):
        order = (0, 1, -1)
        with self._lock:
            idx = order.index(self.target_class) if self.target_class in order else 0
            self.target_class = order[(idx + 1) % len(order)]
            ec = self.target_class
        self._tracker.reset()
        self._aim.reset()
        if ec == 0:
            self.sound_port.play("ct")
        elif ec == 1:
            self.sound_port.play("t")
        else:
            self.sound_port.play("on")

    def toggle_debug(self):
        with self._lock:
            self.show_predictions = not self.show_predictions
            state = self.show_predictions
        self.sound_port.play("on" if state else "off")

    def toggle_boxes(self):
        with self._lock:
            self.show_boxes = not self.show_boxes
            if not self.show_boxes:
                self.last_detections = []
            state = self.show_boxes
        self.sound_port.play("on" if state else "off")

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
        self.sound_port.play("on" if state else "off")

    def switch_record_mode(self):
        modes = list(RECORD_MODES.keys())
        with self._lock:
            idx = modes.index(self.record_mode) if self.record_mode in modes else 0
            self.record_mode = modes[(idx + 1) % len(modes)]

    def take_manual_screenshot(self):
        self.sound_port.play("shot")
        img = self.grabber.grab_pil_rgb()
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        with self._lock:
            rec_mode = self.record_mode
        folder = self.record_base_dir / RECORD_MODES[rec_mode] / "images"
        folder.mkdir(parents=True, exist_ok=True)
        stem = str(folder / f"{rec_mode}_{ts}")
        self.image_store.save_compact(
            img,
            stem,
            fmt=self.cfg.recorder.image_format,
            quality=self.cfg.recorder.image_quality,
        )
        with self._lock:
            self.recorded_count += 1

    def _save_smart_sample(self, frame_bgr: np.ndarray, detections: List[Detection], rec_mode: str):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sub_dir = self.record_base_dir / RECORD_MODES[rec_mode]
        img_dir = sub_dir / "images"
        lbl_dir = sub_dir / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        stem_name = f"{rec_mode}_{ts}"
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        self.image_store.save_compact(
            Image.fromarray(rgb),
            str(img_dir / stem_name),
            fmt=self.cfg.recorder.image_format,
            quality=self.cfg.recorder.image_quality,
        )

        if self.cfg.recorder.save_labels_on_record and detections:
            s = float(self.grabber.crop_size)
            lines = []
            for cls_id, _conf, x1, y1, x2, y2 in detections:
                xc = min(1.0, max(0.0, ((x1 + x2) / 2.0) / s))
                yc = min(1.0, max(0.0, ((y1 + y2) / 2.0) / s))
                bw = min(1.0, max(0.0, (x2 - x1) / s))
                bh = min(1.0, max(0.0, (y2 - y1) / s))
                lines.append(f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{stem_name}.txt").write_text("\n".join(lines), encoding="utf-8")

        with self._lock:
            self.recorded_count += 1

    def _safe_pressed(self, hotkey: str) -> bool:
        return self.input_port.is_pressed(hotkey)

    def _is_moving(self) -> bool:
        return any(self._safe_pressed(k) for k in ("w", "a", "s", "d"))

    def start(self):
        if self._running:
            return
        if self._mouse_tracker is not None:
            try:
                self._mouse_tracker.start()
            except Exception as exc:
                print(f"[Assist] Mouse compensation unavailable: {exc}")
                self._mouse_tracker = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._mouse_tracker is not None:
            try:
                self._mouse_tracker.stop()
            except Exception:
                pass

    def _loop(self):
        self.sound_port.play("start")
        key_time_last = time.perf_counter()
        shoot_time_last = 0.0
        record_time_last = 0.0
        debug_window_open = False
        hit_streak = 0
        shot_key_was_down = False
        shot_last_time = 0.0
        mouse_snap_prev = None
        prev_aim_mx, prev_aim_my = 0.0, 0.0

        try:
            while self._running:
                now = time.perf_counter()
                hk = self.cfg.hotkeys

                can_press_key = (now - key_time_last) >= self.cfg.autoshot.key_press_delay
                can_shoot = (now - shoot_time_last) >= self.cfg.autoshot.activate_cooldown

                shot_key_down = self._safe_pressed(hk.screenshot)
                if shot_key_down and not shot_key_was_down and (now - shot_last_time) >= 0.10:
                    shot_last_time = now
                    self.take_manual_screenshot()
                shot_key_was_down = shot_key_down

                if can_press_key:
                    if self._safe_pressed(hk.toggle_assist):
                        key_time_last = now
                        self.toggle_assist()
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
                    elif hk.toggle_aim and self._safe_pressed(hk.toggle_aim):
                        key_time_last = now
                        self.toggle_aim()

                with self._lock:
                    auto = self.auto_check
                    show_dbg = self.show_predictions
                    show_bx = self.show_boxes
                    enemy_cls = self.target_class
                    det = self._detector
                    is_rec = self.recording
                    rec_mode = self.record_mode

                if is_rec and not self.cfg.recorder.smart_only_detected and (now - record_time_last) >= self.cfg.recorder.interval_sec:
                    record_time_last = now
                    img = self.grabber.grab_pil_rgb()
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    folder = self.record_base_dir / RECORD_MODES[rec_mode] / "images"
                    folder.mkdir(parents=True, exist_ok=True)
                    self.image_store.save_compact(
                        img,
                        str(folder / f"{rec_mode}_{ts}"),
                        fmt=self.cfg.recorder.image_format,
                        quality=self.cfg.recorder.image_quality,
                    )
                    with self._lock:
                        self.recorded_count += 1

                smart_rec = is_rec and self.cfg.recorder.smart_only_detected and det is not None
                trigger_active = auto or self.input_port.is_pressed(hk.hold_activate)
                need_infer = trigger_active or show_bx or show_dbg or smart_rec

                if need_infer and det is not None:
                    det.conf_threshold = self.cfg.model.conf_threshold
                    t0 = time.perf_counter()
                    frame_bgr = self.grabber.grab_bgr()
                    snap_t0 = None
                    if (
                        self._mouse_tracker is not None
                        and self.cfg.aim.compensate_mouse_during_inference
                    ):
                        snap_t0 = self._mouse_tracker.snapshot()
                    raw_dets = det.predict(frame_bgr)
                    lat = (time.perf_counter() - t0) * 1000.0

                    if smart_rec and len(raw_dets) > 0 and (now - record_time_last) >= max(0.5, self.cfg.recorder.interval_sec):
                        record_time_last = now
                        self._save_smart_sample(frame_bgr, raw_dets, rec_mode)

                    mx = 0.0
                    my = 0.0
                    manual_mx = 0.0
                    manual_my = 0.0
                    if snap_t0 is not None:
                        snap_t1 = self._mouse_tracker.snapshot()
                        mx = float(snap_t1.x - snap_t0.x)
                        my = float(snap_t1.y - snap_t0.y)
                        if mouse_snap_prev is not None:
                            manual_mx = float(snap_t1.x - mouse_snap_prev.x)
                            manual_my = float(snap_t1.y - mouse_snap_prev.y)
                        else:
                            manual_mx, manual_my = mx, my
                        mouse_snap_prev = snap_t1
                        if mx or my:
                            vg = self._aim.effective_view_gain()
                            raw_dets = compensate_detections(raw_dets, mx, my, vg)

                    dets_for_debug = list(raw_dets)

                    # 1) сдвигаем живые треки на сдвиг камеры между кадрами
                    vg = self._aim.effective_view_gain()
                    cam_mx = manual_mx + prev_aim_mx
                    cam_my = manual_my + prev_aim_my
                    if cam_mx or cam_my:
                        self._tracker.compensate_camera(-cam_mx * vg, -cam_my * vg)

                    # 2) сглаживаем боксы (устраняет дрожание и мерцание)
                    tracks = self._tracker.update(raw_dets)

                    # 2) сглаженные детекции — во все потребители
                    smooth_dets = [t.as_detection() for t in tracks]
                    self._last_tracks = tracks

                    with self._lock:
                        self.latency_ms = lat
                        self.last_detections = smooth_dets if show_bx else []

                    if show_dbg:
                        self.debug_view.show(frame_bgr, dets_for_debug, enemy_cls, lat)
                        debug_window_open = True
                    elif debug_window_open:
                        self.debug_view.close()
                        debug_window_open = False

                    # 3) аим — по сглаженным, с реальным dt
                    aim_now = time.perf_counter()
                    dt = aim_now - self._last_frame_ts
                    self._last_frame_ts = aim_now
                    if self.aim_enabled and getattr(self.cfg, "aim", None) is not None:
                        step = self._aim.compute_step(
                            smooth_dets,
                            self.grabber.crop_size,
                            enemy_cls,
                            dt=dt,
                            manual_mx=manual_mx,
                            manual_my=manual_my,
                        )
                        if step is not None and (step[0] or step[1]):
                            self.input_port.move_relative(step[0], step[1])
                            prev_aim_mx, prev_aim_my = float(step[0]), float(step[1])
                        else:
                            prev_aim_mx, prev_aim_my = 0.0, 0.0

                    # 4) автовыстрел — тоже по сглаженным детекциям
                    if trigger_active:
                        if is_center_on_target(smooth_dets, self.grabber.crop_size, enemy_cls, self.cfg.autoshot):
                            hit_streak += 1
                        else:
                            hit_streak = 0

                        req_frames = max(1, int(self.cfg.autoshot.confirm_frames))
                        moving_blocked = self.cfg.autoshot.stop_on_move and self._is_moving()

                        if hit_streak >= req_frames and can_shoot and not moving_blocked:
                            self.input_port.click_left()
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
                        self.debug_view.close()
                        debug_window_open = False
                    elif show_dbg and det is None:
                        frame_bgr = self.grabber.grab_bgr()
                        self.debug_view.show_raw(frame_bgr)
                        debug_window_open = True
                    time.sleep(0.005)
        finally:
            if debug_window_open:
                self.debug_view.close()
