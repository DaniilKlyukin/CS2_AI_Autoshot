from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Tuple
import numpy as np

from .models import AppConfig, Detection, EngineStatus, RadarSnapshot


@dataclass(frozen=True)
class MouseSnapshot:
    x: int
    y: int


class MouseDeltaPort(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def snapshot(self) -> MouseSnapshot: ...

    def delta_since(self, snapshot: MouseSnapshot) -> Tuple[int, int]: ...


class ScreenGrabberPort(Protocol):
    crop_size: int
    region: tuple[int, int, int, int]

    def grab_bgr(self) -> np.ndarray: ...

    def grab_pil_rgb(self) -> object: ...


class DetectorPort(Protocol):
    conf_threshold: float

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]: ...


class InputPort(Protocol):
    def is_pressed(self, key: str) -> bool: ...

    def is_lmb_down(self) -> bool: ...

    def click_left(self) -> None: ...

    def move_relative(self, dx, dy) -> None: ...

    def read_next_key(self) -> str: ...


class SoundPort(Protocol):
    def play(self, name: str) -> None: ...


class DebugViewPort(Protocol):
    def show(self, frame_bgr: np.ndarray, detections: List[Detection], enemy_cls: int, latency_ms: float) -> None: ...

    def show_raw(self, frame_bgr: np.ndarray) -> None: ...

    def close(self) -> None: ...

    @property
    def is_open(self) -> bool: ...


class ImageStorePort(Protocol):
    def save_compact(
        self,
        image: object,
        stem_path: str,
        fmt: str = "jpg",
        quality: int = 92,
    ) -> str: ...


class ShellPort(Protocol):
    def open_folder(self, path: str) -> None: ...

    def launch(self, exe: str) -> None: ...


class ConfigPort(Protocol):
    def load(self, path: str) -> AppConfig: ...

    def save(self, cfg: AppConfig, path: str) -> None: ...


class AudioLoopbackPort(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def get_state(self) -> RadarSnapshot: ...

    def is_available(self) -> bool: ...

    device_info_text: str

    channel_debug_text: str


class TrainingPort(Protocol):
    def train(self, epochs: int, batch: int, base_model: str, data_yaml: str) -> str: ...

    def export(self, weights: str, fmt: str) -> str: ...
