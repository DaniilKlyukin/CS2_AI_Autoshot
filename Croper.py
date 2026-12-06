import cv2
import dxcam
import numpy as np
from mss import mss
from PIL import Image


class Croper:
    def __init__(self, crop_size: int = 512, use_dxcam: bool = True):
        self.images_folder = "images"
        self.crop_size = crop_size
        self.use_dxcam = use_dxcam
        self.sct = mss()

        self.camera = None
        if self.use_dxcam:
            try:
                # Явно просим BGR, т.к. OpenCV и Ultralytics YOLO работают в BGR
                self.camera = dxcam.create(output_idx=0, output_color="BGR")
                screen = self.camera.grab()
                if screen is None:
                    # Если экран статичен при старте, берём размеры через mss
                    monitor = self.sct.monitors[1]
                    self.screen_width = monitor["width"]
                    self.screen_height = monitor["height"]
                else:
                    self.screen_height, self.screen_width = screen.shape[:2]
            except Exception as e:
                print(f"DXCam init failed ({e}), fallback to MSS")
                self.camera = None
                monitor = self.sct.monitors[1]
                self.screen_width = monitor["width"]
                self.screen_height = monitor["height"]
        else:
            monitor = self.sct.monitors[1]
            self.screen_width = monitor["width"]
            self.screen_height = monitor["height"]

        self.bounding_box = {}
        self.region = ()
        self.set_crop_bounding_box()

    def set_crop_bounding_box(self):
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

    def crop_screen_bgr(self) -> np.ndarray:
        """Возвращает кроп центра экрана в формате BGR (H, W, 3) для YOLO/OpenCV."""
        if self.camera is not None:
            frame = self.camera.grab(region=self.region)
            if frame is not None:
                return frame

        # Fallback на MSS: grab возвращает BGRA, отрезаем альфа-канал -> BGR
        return np.array(self.sct.grab(self.bounding_box))[:, :, :3]

    def crop_screen_pil(self) -> Image.Image:
        """Возвращает кроп центра экрана в формате PIL Image (RGB) для сохранения."""
        bgr = self.crop_screen_bgr()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)