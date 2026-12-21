import ctypes
import threading
import time
from typing import Optional

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:
    pyaudio = None

from src.domain.models import RadarSnapshot, SoundRadarConfig
from src.domain.ports import AudioLoopbackPort
from src.domain import radar_dsp


class WasapiLoopbackAdapter(AudioLoopbackPort):
    def __init__(self, cfg: SoundRadarConfig):
        self.cfg = cfg
        self._pa = None
        self._stream = None
        self._running = False
        self._lock = threading.Lock()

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

    def start(self) -> None:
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

    def stop(self) -> None:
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

    def _is_own_shot_active(self, now: float) -> bool:
        if not self.cfg.ignore_own_shots:
            return False
        try:
            if ctypes_get_async_key_state():
                self._last_lmb_time = now
                return True
        except Exception:
            pass
        return (now - self._last_lmb_time) * 1000.0 < float(self.cfg.own_shot_mute_ms)

    def _audio_callback(self, in_data, _frame_count, _time_info, _status):
        if not self._running:
            return (None, pyaudio.paComplete)

        now = time.perf_counter()
        if self._is_own_shot_active(now):
            with self._lock:
                self.levels *= self.cfg.decay
                self._last_audio_time = now
            return (None, pyaudio.paContinue)

        try:
            raw = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
            samples = raw.reshape(-1, self.channels)

            n_sec = max(4, int(self.cfg.sectors))
            ch_rms = np.sqrt(np.mean(samples ** 2, axis=0))
            if self.channels >= 8:
                self.channel_debug_text = (
                    f"FL:{ch_rms[0]:.2f} FR:{ch_rms[1]:.2f} FC:{ch_rms[2]:.2f} | "
                    f"BL:{ch_rms[4]:.2f} BR:{ch_rms[5]:.2f} SL:{ch_rms[6]:.2f} SR:{ch_rms[7]:.2f}"
                )
            elif self.channels >= 6:
                self.channel_debug_text = (
                    f"FL:{ch_rms[0]:.2f} FR:{ch_rms[1]:.2f} FC:{ch_rms[2]:.2f} | "
                    f"BL:{ch_rms[4]:.2f} BR:{ch_rms[5]:.2f}"
                )
            else:
                r_val = ch_rms[1] if self.channels >= 2 else ch_rms[0]
                self.channel_debug_text = f"L:{ch_rms[0]:.2f} R:{r_val:.2f} (2.0 Stereo)"

            energies, shape, self._last_surround_time = radar_dsp.compute_sector_energies(
                samples=samples,
                channels=self.channels,
                sample_rate=self.sample_rate,
                num_sectors=n_sec,
                noise_floor=self.cfg.noise_floor,
                sensitivity=self.cfg.sensitivity,
                shape_mode=self.cfg.shape_mode,
                last_surround_time=self._last_surround_time,
                now=now,
                decay=self.cfg.decay,
                levels=self.levels,
            )

            eff = np.maximum(0.0, energies - self.cfg.noise_floor)
            instant_levels = np.clip((eff * self.cfg.sensitivity * 4.5) ** 0.52, 0.0, 1.0)

            with self._lock:
                self.effective_shape = shape
                if len(self.levels) != n_sec:
                    self.levels = np.zeros(n_sec, dtype=np.float32)
                self.levels = np.maximum(instant_levels, self.levels * self.cfg.decay)
                self._last_audio_time = now
        except Exception:
            pass

        return (None, pyaudio.paContinue)

    def get_state(self) -> RadarSnapshot:
        n_sec = max(4, int(self.cfg.sectors))
        now = time.perf_counter()
        forced_shape = self.cfg.shape_mode if self.cfg.shape_mode in ("circle", "semicircle") else None

        with self._lock:
            if len(self.levels) != n_sec:
                self.levels = np.zeros(n_sec, dtype=np.float32)
            if self._last_audio_time > 0 and (now - self._last_audio_time) > 0.06:
                self.levels *= self.cfg.decay
                if float(np.max(self.levels)) < 0.01:
                    self.levels.fill(0.0)
            shape = forced_shape or self.effective_shape
            return RadarSnapshot(
                levels=self.levels.tolist(),
                shape=shape,
                device_info=self.device_info_text,
                channel_debug=self.channel_debug_text,
            )


def ctypes_get_async_key_state() -> bool:
    return ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000
