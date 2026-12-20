import threading
from typing import Optional
import cv2
import dxcam
import numpy as np
from mss import mss
from PIL import Image

from src.domain.ports import ScreenGrabberPort


class ScreenCapture(ScreenGrabberPort):
    def __init__(
        self,
        fov_crop_ratio: float = 0.4444,
        fixed_crop_size: Optional[int] = None,
        use_dxcam: bool = True,
    ):
        self._local = threading.local()
        self.camera = None

        sct = self._get_sct()
        monitor = sct.monitors[1]
        self.screen_width = monitor["width"]
        self.screen_height = monitor["height"]

        if use_dxcam:
            try:
                self.camera = dxcam.create(output_idx=0, output_color="BGR")
                test_frame = self.camera.grab()
                if test_frame is not None:
                    self.screen_height, self.screen_width = test_frame.shape[:2]
            except Exception as exc:
                print(f"[Capture] DXCam недоступен ({exc}), используется MSS.")
                self.camera = None

        if fixed_crop_size is not None:
            raw_size = int(fixed_crop_size)
        else:
            raw_size = int(round(self.screen_height * fov_crop_ratio))
            raw_size += raw_size % 2

        self.crop_size = min(raw_size, self.screen_width, self.screen_height)

        x0 = (self.screen_width - self.crop_size) // 2
        y0 = (self.screen_height - self.crop_size) // 2
        x1 = x0 + self.crop_size
        y1 = y0 + self.crop_size

        self.region = (x0, y0, x1, y1)
        self.bounding_box = {
            "top": y0,
            "left": x0,
            "width": self.crop_size,
            "height": self.crop_size,
        }
        print(
            f"[Capture] Экран: {self.screen_width}x{self.screen_height} | "
            f"Кроп: {self.crop_size}x{self.crop_size} | DXCam: {self.camera is not None}"
        )

    def _get_sct(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss()
            self._local.sct = sct
        return sct

    def grab_bgr(self) -> np.ndarray:
        if self.camera is not None:
            try:
                frame = self.camera.grab(region=self.region)
                if frame is not None:
                    return frame
            except Exception:
                pass

        return np.array(self._get_sct().grab(self.bounding_box))[:, :, :3]

    def grab_pil_rgb(self) -> Image.Image:
        bgr = self.grab_bgr()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
