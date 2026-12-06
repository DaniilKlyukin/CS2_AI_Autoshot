from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO


Detection = Tuple[int, float, float, float, float, float]


class PlayerDetector:
    CLASS_NAMES = {0: "CT", 1: "T"}
    CLASS_COLORS_BGR = {
        0: (255, 110, 0),  # Синий для CT
        1: (0, 60, 255),   # Красный для T
    }

    def __init__(self, weights_path: str, img_size: int = 640, conf_threshold: float = 0.45, iou_threshold: float = 0.45):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Файл весов не найден: {self.weights_path}\n"
                f"Сначала обучите модель через train.py и скопируйте best.pt в {self.weights_path}"
            )

        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.has_cuda = torch.cuda.is_available()
        self.device = 0 if self.has_cuda else "cpu"
        self.use_half = self.has_cuda and self.weights_path.suffix.lower() == ".pt"

        print(f"[Detector] Загрузка {self.weights_path} (device={self.device}, imgsz={self.img_size})")
        self.model = YOLO(str(self.weights_path), task="detect")

        # Прогрев модели
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.predict(dummy)

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.img_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )

        detections: List[Detection] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                detections.append((int(cls_id), float(conf), float(x1), float(y1), float(x2), float(y2)))

        return detections

    def draw_debug(
        self,
        frame_bgr: np.ndarray,
        detections: List[Detection],
        enemy_class: int,
        latency_ms: float,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2

        cv2.drawMarker(vis, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)

        for cls_id, conf, x1, y1, x2, y2 in detections:
            color = self.CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
            thickness = 2 if cls_id == enemy_class else 1
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

            label = f"{self.CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"
            cv2.putText(vis, label, (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        target_name = self.CLASS_NAMES.get(enemy_class, str(enemy_class))
        cv2.putText(vis, f"{latency_ms:.1f} ms | Target: {target_name}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        return vis