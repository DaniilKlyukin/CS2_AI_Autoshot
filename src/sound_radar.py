import ctypes
import threading
import time
import tkinter as tk
from typing import Dict, List

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:
    pyaudio = None

from src.config import SoundRadarConfig


SURROUND_51_ANGLES: Dict[int, float] = {
    0: -45.0,
    1: 45.0,
    2: 0.0,
    4: -135.0,
    5: 135.0,
}

SURROUND_71_ANGLES: Dict[int, float] = {
    0: -45.0,
    1: 45.0,
    2: 0.0,
    4: -150.0,
    5: 150.0,
    6: -90.0,
    7: 90.0,
}


def _lerp_color(t: float) -> str:
    t = max(0.0, min(1.0, t))
    if t <= 0.02:
        return "#181d27"

    if t < 0.45:
        k = t / 0.45
        r = int(24 + (255 - 24) * k)
        g = int(40 + (208 - 40) * k)
        b = int(58 + (0 - 58) * k)
    else:
        k = (t - 0.45) / 0.55
        r = 255
        g = int(208 + (46 - 208) * k)
        b = int(0 + (31 - 0) * k)

    return f"#{r:02x}{g:02x}{b:02x}"


class SoundRadarEngine:
    def __init__(self, cfg: SoundRadarConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._pa = None
        self._stream = None
        self._running = False

        self.channels = 2
        self.sample_rate = 48000
        self.device_info_text = "Не запущен"
        self.channel_debug_text = ""
        self.levels = np.zeros(max(4, cfg.sectors), dtype=np.float32)
        self._last_audio_time = 0.0
        self._last_surround_time = 0.0
        self._last_lmb_time = 0.0
        self.effective_shape = "semicircle" if cfg.shape_mode == "semicircle" else "circle"

    def is_available(self) -> bool:
        return pyaudio is not None

    def start(self):
        if self._running:
            return
        if pyaudio is None:
            self.device_info_text = "Установите: pip install PyAudioWPatch"
            return

        try:
            self._pa = pyaudio.PyAudio()
            wasapi_info = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = self._pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

            if not default_speakers.get("isLoopbackDevice", False):
                found = None
                for loopback in self._pa.get_loopback_device_info_generator():
                    if default_speakers["name"] in loopback["name"]:
                        found = loopback
                        break
                if found is None:
                    raise RuntimeError("Не найдено WASAPI Loopback устройство вывода.")
                default_speakers = found

            self.channels = int(default_speakers["maxInputChannels"])
            self.sample_rate = int(default_speakers["defaultSampleRate"])
            mode_str = (
                "7.1 Surround" if self.channels >= 8
                else "5.1 Surround" if self.channels >= 6
                else f"{self.channels}ch Stereo"
            )
            self.device_info_text = f"{default_speakers['name']} | {mode_str}"

            self._running = True
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                frames_per_buffer=1024,
                input=True,
                input_device_index=default_speakers["index"],
                stream_callback=self._audio_callback,
            )
            self._stream.start_stream()
        except Exception as exc:
            self.device_info_text = f"Ошибка аудио: {exc}"
            self.stop()

    def stop(self):
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def _resolve_shape(self, has_real_surround_now: bool) -> str:
        mode = self.cfg.shape_mode
        if mode in ("circle", "semicircle"):
            return mode

        now = time.perf_counter()
        if has_real_surround_now:
            self._last_surround_time = now
            return "circle"
        # Держим 360° ещё 3 сек после последнего тылового сигнала, чтобы форма не мигала
        if self._last_surround_time > 0 and (now - self._last_surround_time) < 3.0:
            return "circle"
        return "semicircle"

    def _project_angles_to_sectors(
        self,
        angles_deg: np.ndarray,
        bin_rms: np.ndarray,
        num_sectors: int,
        shape: str,
    ) -> np.ndarray:
        if shape == "semicircle":
            # Сворачиваем углы >90° в переднюю полусферу [-90°, +90°]
            folded = np.where(
                np.abs(angles_deg) > 90.0,
                np.sign(angles_deg) * (180.0 - np.abs(angles_deg)),
                angles_deg,
            )
            step = 180.0 / num_sectors
            sector_centers = -90.0 + (np.arange(num_sectors, dtype=np.float32) + 0.5) * step
            diff = sector_centers[:, None] - folded[None, :]
            sigma = max(10.0, 90.0 / num_sectors)
        else:
            sector_centers = np.arange(num_sectors, dtype=np.float32) * (360.0 / num_sectors)
            diff = (sector_centers[:, None] - angles_deg[None, :] + 180.0) % 360.0 - 180.0
            sigma = max(15.0, 160.0 / num_sectors)

        weights = np.exp(-0.5 * (diff / sigma) ** 2)
        weights[np.abs(diff) > (sigma * 2.2)] = 0.0
        return np.sqrt(np.sum((bin_rms[None, :] ** 2) * weights, axis=1)).astype(np.float32)

    def _compute_sector_energies(self, samples: np.ndarray, num_sectors: int):
        ch_rms_all = np.sqrt(np.mean(samples ** 2, axis=0))
        front_rms = float(np.sqrt(np.mean(ch_rms_all[:2] ** 2)))
        rear_rms = float(np.sqrt(np.mean(ch_rms_all[4:] ** 2))) if self.channels >= 6 else 0.0
        has_real_surround = (self.channels >= 6) and (rear_rms > max(1e-4, 0.05 * front_rms))
        shape = self._resolve_shape(has_real_surround)

        if self.channels >= 8:
            self.channel_debug_text = (
                f"FL:{ch_rms_all[0]:.2f} FR:{ch_rms_all[1]:.2f} FC:{ch_rms_all[2]:.2f} | "
                f"BL:{ch_rms_all[4]:.2f} BR:{ch_rms_all[5]:.2f} SL:{ch_rms_all[6]:.2f} SR:{ch_rms_all[7]:.2f}"
            )
        elif self.channels >= 6:
            self.channel_debug_text = (
                f"FL:{ch_rms_all[0]:.2f} FR:{ch_rms_all[1]:.2f} FC:{ch_rms_all[2]:.2f} | "
                f"BL:{ch_rms_all[4]:.2f} BR:{ch_rms_all[5]:.2f}"
            )
        else:
            l_val = ch_rms_all[0]
            r_val = ch_rms_all[1] if self.channels >= 2 else l_val
            self.channel_debug_text = f"L:{l_val:.2f} R:{r_val:.2f} (2.0 Stereo)"

        rms_total = float(np.sqrt(np.mean(samples ** 2)))
        if rms_total <= self.cfg.noise_floor:
            return np.zeros(num_sectors, dtype=np.float32), shape

        n = len(samples)
        win = np.hanning(n)[:, None]
        spec = np.fft.rfft(samples * win, axis=0)
        freqs = np.fft.rfftfreq(n, d=1.0 / max(8000, self.sample_rate))

        band = (freqs >= 150.0) & (freqs <= 6500.0)
        if not np.any(band):
            return np.zeros(num_sectors, dtype=np.float32), shape

        if has_real_surround:
            ch_map = SURROUND_71_ANGLES if self.channels >= 8 else SURROUND_51_ANGLES
            ch_indices = [idx for idx in ch_map.keys() if idx < self.channels]
            ch_rad = np.deg2rad([ch_map[idx] for idx in ch_indices])

            mags = np.abs(spec[band][:, ch_indices])
            power = np.sum(mags ** 2, axis=1)
            total_power = float(np.sum(power)) + 1e-12
            bin_rms = rms_total * np.sqrt(power / total_power)

            vx = np.sum(mags * np.sin(ch_rad)[None, :], axis=1)
            vy = np.sum(mags * np.cos(ch_rad)[None, :], axis=1)
            angles_deg = np.rad2deg(np.arctan2(vx, vy))
            return self._project_angles_to_sectors(angles_deg, bin_rms, num_sectors, shape), shape

        mag_l = np.abs(spec[band, 0])
        mag_r = np.abs(spec[band, 1]) if self.channels >= 2 else mag_l

        power = 0.5 * (mag_l ** 2 + mag_r ** 2)
        total_power = float(np.sum(power)) + 1e-12
        bin_rms = rms_total * np.sqrt(power / total_power)

        pan = (mag_r - mag_l) / (mag_r + mag_l + 1e-8)
        angles_deg = pan * 90.0
        return self._project_angles_to_sectors(angles_deg, bin_rms, num_sectors, shape), shape

    def _is_own_shot_active(self) -> bool:
        if not self.cfg.ignore_own_shots:
            return False
        now = time.perf_counter()
        try:
            if ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000:
                self._last_lmb_time = now
                return True
        except Exception:
            pass
        return (now - self._last_lmb_time) * 1000.0 < float(self.cfg.own_shot_mute_ms)

    def _audio_callback(self, in_data, _frame_count, _time_info, _status):
        if not self._running:
            return (None, pyaudio.paComplete)

        if self._is_own_shot_active():
            with self._lock:
                self.levels *= self.cfg.decay
                self._last_audio_time = time.perf_counter()
            return (None, pyaudio.paContinue)

        try:
            raw = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
            samples = raw.reshape(-1, self.channels)

            n_sec = max(4, int(self.cfg.sectors))
            energies, shape = self._compute_sector_energies(samples, n_sec)

            eff = np.maximum(0.0, energies - self.cfg.noise_floor)
            instant_levels = np.clip((eff * self.cfg.sensitivity * 4.5) ** 0.52, 0.0, 1.0)

            with self._lock:
                self.effective_shape = shape
                if len(self.levels) != n_sec:
                    self.levels = np.zeros(n_sec, dtype=np.float32)
                self.levels = np.maximum(instant_levels, self.levels * self.cfg.decay)
                self._last_audio_time = time.perf_counter()
        except Exception:
            pass

        return (None, pyaudio.paContinue)

    def get_state(self):
        n_sec = max(4, int(self.cfg.sectors))
        now = time.perf_counter()
        # Если audio callback молчит (тишина в Windows), всё равно учитываем ручное переключение shape_mode
        forced_shape = self.cfg.shape_mode if self.cfg.shape_mode in ("circle", "semicircle") else None

        with self._lock:
            if len(self.levels) != n_sec:
                self.levels = np.zeros(n_sec, dtype=np.float32)
            if self._last_audio_time > 0 and (now - self._last_audio_time) > 0.06:
                self.levels *= self.cfg.decay
                if float(np.max(self.levels)) < 0.01:
                    self.levels.fill(0.0)
            shape = forced_shape or self.effective_shape
            return self.levels.tolist(), shape


class SoundRadarOverlay:
    TRANSPARENT_KEY = "#010101"

    def __init__(self, root: tk.Tk, cfg: SoundRadarConfig):
        self.cfg = cfg
        self.win = tk.Toplevel(root)
        self.win.title("CS2 Sound Radar")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", cfg.opacity)
        try:
            self.win.attributes("-toolwindow", True)
            self.win.attributes("-transparentcolor", self.TRANSPARENT_KEY)
        except tk.TclError:
            pass

        self.win.configure(bg=self.TRANSPARENT_KEY)
        self.win.geometry(f"+{cfg.x}+{cfg.y}")

        self.canvas = tk.Canvas(
            self.win,
            width=cfg.size,
            height=cfg.size,
            bg=self.TRANSPARENT_KEY,
            highlightthickness=0,
        )
        self.canvas.pack()

        self._drag_x = 0
        self._drag_y = 0
        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)

        self._built_size = -1
        self._built_sectors = -1
        self._built_shape = ""
        self.sector_ids: List[int] = []
        self.rebuild_geometry("semicircle" if cfg.shape_mode == "semicircle" else "circle")

        if not cfg.enabled:
            self.win.withdraw()

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.win.winfo_x() + (event.x - self._drag_x)
        y = self.win.winfo_y() + (event.y - self._drag_y)
        self.win.geometry(f"+{x}+{y}")
        self.cfg.x = x
        self.cfg.y = y

    def set_opacity(self, val: float):
        self.win.attributes("-alpha", val)

    def rebuild_geometry(self, shape: str):
        size = int(self.cfg.size)
        n_sec = max(4, int(self.cfg.sectors))
        if size == self._built_size and n_sec == self._built_sectors and shape == self._built_shape:
            return

        self._built_size = size
        self._built_sectors = n_sec
        self._built_shape = shape

        self.canvas.delete("all")
        self.sector_ids.clear()

        pad = 4
        outer_r = (size / 2.0) - pad
        inner_r = outer_r * 0.24
        cx = size / 2.0

        if shape == "semicircle":
            cy = outer_r + pad
            height = int(cy + inner_r + 6)
            self.canvas.config(width=size, height=height)

            # Подложка полукруга
            self.canvas.create_arc(
                cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
                start=0, extent=180, style=tk.PIESLICE,
                fill="#10131a", outline="#323b4a", width=2,
            )

            step = 180.0 / n_sec
            gap = min(2.0, step * 0.12)
            extent = step - gap

            for i in range(n_sec):
                center_cw = -90.0 + (i + 0.5) * step
                tk_start = 90.0 - (center_cw + extent / 2.0)
                arc_id = self.canvas.create_arc(
                    cx - outer_r + 3, cy - outer_r + 3,
                    cx + outer_r - 3, cy + outer_r - 3,
                    start=tk_start, extent=extent, style=tk.PIESLICE,
                    fill="#181d27", outline="#10131a", width=1,
                )
                self.sector_ids.append(arc_id)

            mid_r = outer_r * 0.62
            self.canvas.create_arc(
                cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
                start=0, extent=180, style=tk.ARC,
                outline="#252c38", width=1, dash=(3, 3),
            )
        else:
            cy = size / 2.0
            self.canvas.config(width=size, height=size)

            self.canvas.create_oval(
                cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
                fill="#10131a", outline="#323b4a", width=2,
            )

            step = 360.0 / n_sec
            gap = min(2.0, step * 0.12)
            extent = step - gap

            for i in range(n_sec):
                center_cw = i * step
                tk_start = 90.0 - (center_cw + extent / 2.0)
                arc_id = self.canvas.create_arc(
                    cx - outer_r + 3, cy - outer_r + 3,
                    cx + outer_r - 3, cy + outer_r - 3,
                    start=tk_start, extent=extent, style=tk.PIESLICE,
                    fill="#181d27", outline="#10131a", width=1,
                )
                self.sector_ids.append(arc_id)

            mid_r = outer_r * 0.62
            self.canvas.create_oval(
                cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
                outline="#252c38", width=1, dash=(3, 3),
            )

        # Центр игрока и зелёная стрелка вперёд
        self.canvas.create_oval(
            cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r,
            fill="#0d1016", outline="#4a5568", width=1.5,
        )
        arrow_h = max(5.0, inner_r * 0.55)
        arrow_w = max(4.0, inner_r * 0.40)
        self.canvas.create_polygon(
            cx, cy - arrow_h,
            cx - arrow_w, cy + arrow_h * 0.6,
            cx, cy + arrow_h * 0.25,
            cx + arrow_w, cy + arrow_h * 0.6,
            fill="#00e676", outline="",
        )

    def sync(self, enabled: bool, levels: List[float], shape: str):
        is_visible = bool(self.win.winfo_viewable())
        if enabled and not is_visible:
            self.win.deiconify()
        elif not enabled and is_visible:
            self.win.withdraw()

        if not enabled:
            return

        self.rebuild_geometry(shape)
        for arc_id, lvl in zip(self.sector_ids, levels):
            self.canvas.itemconfig(arc_id, fill=_lerp_color(lvl))
