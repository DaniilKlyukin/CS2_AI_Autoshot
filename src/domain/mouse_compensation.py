import threading
from typing import Optional, Tuple

from src.domain.ports import MouseSnapshot


class MouseAccumulator:
    """Аккумулятор относительных дельт мыши.

    События с h_device == 0 приходят от программной инъекции
    (SendInput/mouse_event) и по умолчанию игнорируются, чтобы не
    компенсировать дважды собственные шаги прицела.
    """

    def __init__(self, ignore_injected: bool = True) -> None:
        self._ignore_injected = ignore_injected
        self._lock = threading.Lock()
        self._total_x = 0
        self._total_y = 0

    def add(self, dx: int, dy: int, h_device: Optional[int] = None) -> None:
        if self._ignore_injected and not h_device:
            return
        with self._lock:
            self._total_x += int(dx)
            self._total_y += int(dy)

    def snapshot(self) -> MouseSnapshot:
        with self._lock:
            return MouseSnapshot(self._total_x, self._total_y)

    def delta_since(self, snapshot: MouseSnapshot) -> Tuple[int, int]:
        with self._lock:
            return self._total_x - snapshot.x, self._total_y - snapshot.y
