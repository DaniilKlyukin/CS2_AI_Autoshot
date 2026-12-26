from typing import List, Optional
import cv2
import numpy as np

from src.domain.models import Detection
from src.domain.ports import DebugViewPort


class CvDebugWindow(DebugViewPort):
    def __init__(self, window_name: str = " YOLO Debug"):
        self.window_name = window_name
        self._is_open = False

    def show(
        self,
        frame_bgr: np.ndarray,
        detections: List[Detection],
        enemy_cls: int,
        latency_ms: float,
    ) -> None:
        try:
            vis = self._draw_debug(frame_bgr, detections, enemy_cls, latency_ms)
            cv2.imshow(self.window_name, vis)
            cv2.waitKey(1)
            self._is_open = True
        except Exception:
            self._is_open = False

    def show_raw(self, frame_bgr: np.ndarray) -> None:
        try:
            cv2.imshow(self.window_name, frame_bgr)
            cv2.waitKey(1)
            self._is_open = True
        except Exception:
            self._is_open = False

    def close(self) -> None:
        if not self._is_open:
            return
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        self._is_open = False

    @property
    def is_open(self) -> bool:
        return self._is_open

    @staticmethod
    def _draw_debug(
        frame_bgr: np.ndarray,
        detections: List[Detection],
        target_class: int,
        latency_ms: float,
    ) -> np.ndarray:
        CLASS_NAMES = {0: "CT", 1: "T"}
        CLASS_COLORS_BGR = {
            0: (255, 110, 0),
            1: (0, 60, 255),
        }

        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2

        cv2.drawMarker(vis, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)

        for cls_id, conf, x1, y1, x2, y2 in detections:
            color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
            thickness = 2 if cls_id == target_class else 1
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

            label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"
            cv2.putText(vis, label, (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        target_name = CLASS_NAMES.get(target_class, str(target_class))
        cv2.putText(vis, f"{latency_ms:.1f} ms | Target: {target_name}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        return vis
