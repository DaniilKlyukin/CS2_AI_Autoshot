import threading
import time

from src.domain.models import RadarSnapshot, SoundRadarConfig
from src.domain.ports import AudioLoopbackPort, InputPort


class RadarService:
    def __init__(self, cfg: SoundRadarConfig, audio_port: AudioLoopbackPort, input_port: InputPort):
        self.cfg = cfg
        self.audio_port = audio_port
        self.input_port = input_port
        self._lock = threading.Lock()
        self._running = False
        self.visible = cfg.enabled

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.audio_port.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self.audio_port.stop()

    def toggle(self) -> bool:
        with self._lock:
            self.visible = not self.visible
            vis = self.visible
        if vis:
            self.start()
        else:
            self.stop()
        return vis

    def get_state(self) -> RadarSnapshot:
        if not self._running:
            return RadarSnapshot(
                levels=[0.0] * max(4, int(self.cfg.sectors)),
                shape="circle",
                device_info=self.audio_port.device_info_text,
                channel_debug=self.audio_port.channel_debug_text,
            )
        return self.audio_port.get_state()

    @property
    def is_available(self) -> bool:
        return self.audio_port.is_available()
