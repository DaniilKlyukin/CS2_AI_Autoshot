import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.domain.models import AppConfig, RadarSnapshot


class FakeGrabber:
    def __init__(self, crop_size: int = 640, frame=None):
        self.crop_size = crop_size
        self.region = (0, 0, crop_size, crop_size)
        self._frame = (
            frame if frame is not None
            else np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        )

    def grab_bgr(self):
        return self._frame

    def grab_pil_rgb(self):
        rgb = np.ascontiguousarray(self._frame[:, :, ::-1])
        return Image.fromarray(rgb)


class FakeDetector:
    def __init__(self, detections=None, weights_name: str = "fake.pt", has_cuda: bool = False):
        self.conf_threshold = 0.45
        self._detections = list(detections or [])
        self.weights_path = Path(weights_name)
        self.has_cuda = has_cuda
        self.ort_session = None

    def predict(self, frame_bgr):
        return list(self._detections)


class FakeInput:
    def __init__(self):
        self.pressed = set()
        self.lmb_down = False
        self.clicks = 0
        self.moves = []
        self._next_keys = []
        self.first_press_event = threading.Event()

    def is_pressed(self, key):
        self.first_press_event.set()
        return key in self.pressed

    def is_lmb_down(self):
        return self.lmb_down

    def click_left(self):
        self.clicks += 1

    def move_relative(self, dx, dy):
        self.moves.append((dx, dy))

    def read_next_key(self):
        return self._next_keys.pop(0) if self._next_keys else ""


class FakeSound:
    def __init__(self):
        self.played = []

    def play(self, name):
        self.played.append(name)


class FakeImageStore:
    def __init__(self):
        self.saved = []

    def save_compact(self, image, stem_path, fmt="jpg", quality=92):
        self.saved.append((stem_path, fmt, quality))
        return stem_path


class FakeDebugView:
    def __init__(self):
        self.shown = []
        self.shown_raw = 0
        self.closed = 0
        self.is_open = False

    def show(self, frame_bgr, detections, enemy_cls, latency_ms):
        self.shown.append((len(detections), enemy_cls, latency_ms))
        self.is_open = True

    def show_raw(self, frame_bgr):
        self.shown_raw += 1

    def close(self):
        self.closed += 1
        self.is_open = False


class FakeAudioPort:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.device_info_text = "fake device"
        self.channel_debug_text = "fake channels"
        self._state = RadarSnapshot(
            levels=[0.0] * 8, shape="circle",
            device_info="fake", channel_debug="fake",
        )

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def get_state(self):
        return self._state

    def is_available(self):
        return True


@pytest.fixture
def make_cfg():
    """Собирает AppConfig с точечными overrides по секциям."""
    def _make(**overrides):
        cfg = AppConfig()
        for section, values in overrides.items():
            if isinstance(values, dict):
                section_obj = getattr(cfg, section)
                for k, v in values.items():
                    setattr(section_obj, k, v)
            else:
                setattr(cfg, section, values)
        return cfg
    return _make
