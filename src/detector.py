from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import onnxruntime as ort
except ImportError:
    ort = None


Detection = Tuple[int, float, float, float, float, float]


class PlayerDetector:
    CLASS_NAMES = {0: "CT", 1: "T"}
    CLASS_COLORS_BGR = {
        0: (255, 110, 0),  # Синий для CT
        1: (0, 60, 255),   # Красный для T
    }

    def __init__(
        self,
        weights_path: str = "auto",
        img_size: int = 640,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ):
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.has_cuda = torch.cuda.is_available()

        self.ort_session = None
        self.ort_input_name = None
        self.ort_is_fp16 = False
        self.model = None
        self.device = 0 if self.has_cuda else "cpu"
        self.use_half = False

        self.weights_path = self._resolve_weights(weights_path)
        self._load_backend(self.weights_path)

        # Прогрев модели перед игрой
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.predict(dummy)

    def _resolve_weights(self, weights_path: str) -> Path:
        if weights_path != "auto":
            p = Path(weights_path)
            if not p.exists():
                raise FileNotFoundError(f"Файл весов не найден: {p}")
            return p

        models_dir = Path("models")
        engine_p = models_dir / "best.engine"
        pt_p = models_dir / "best.pt"
        onnx_p = models_dir / "best.onnx"

        if self.has_cuda:
            # На NVIDIA лучший порядок: .engine -> .pt (FP16) -> .onnx
            if engine_p.exists():
                return engine_p
            if pt_p.exists():
                return pt_p
            if onnx_p.exists():
                return onnx_p
        else:
            # На AMD / Intel / CPU лучший порядок: .onnx (DirectML/CPU) -> автоэкспорт из .pt -> .pt
            if onnx_p.exists():
                return onnx_p
            if pt_p.exists():
                if ort is not None:
                    print("[Detector] CUDA не найдена. Автоконвертация best.pt -> best.onnx для DirectML/CPU...")
                    exported = Path(
                        YOLO(str(pt_p)).export(format="onnx", imgsz=self.img_size, half=False, simplify=True, device="cpu")
                    )
                    if exported.resolve() != onnx_p.resolve():
                        exported.replace(onnx_p)
                    return onnx_p
                return pt_p

        raise FileNotFoundError(
            "В папке 'models/' не найдены веса (best.pt / best.onnx / best.engine)."
        )

    def _get_ort_providers(self) -> List[str]:
        if ort is None:
            return []
        available = ort.get_available_providers()
        priority = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        selected = [p for p in priority if p in available]
        return selected or available

    def _load_backend(self, path: Path):
        suffix = path.suffix.lower()

        if suffix == ".onnx" and ort is not None:
            providers = self._get_ort_providers()
            sess_opts = ort.SessionOptions()
            if "DmlExecutionProvider" in providers:
                sess_opts.enable_mem_pattern = False

            self.ort_session = ort.InferenceSession(str(path), sess_options=sess_opts, providers=providers)
            input_meta = self.ort_session.get_inputs()[0]
            self.ort_input_name = input_meta.name
            self.ort_is_fp16 = "float16" in input_meta.type
            print(f"[Detector] Режим: ONNX Runtime | Файл: {path} | Провайдеры: {self.ort_session.get_providers()}")
            return

        # Для .engine и .pt (а также .onnx, если не установлен onnxruntime)
        self.use_half = self.has_cuda and suffix == ".pt"
        self.model = YOLO(str(path), task="detect")
        gpu_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        print(f"[Detector] Режим: Ultralytics | Файл: {path} | Устройство: {gpu_name} (FP16={self.use_half})")

    def _predict_onnx(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        if h != self.img_size or w != self.img_size:
            resized = cv2.resize(frame_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        dtype = np.float16 if self.ort_is_fp16 else np.float32
        blob = (rgb.astype(np.float32) / 255.0).astype(dtype)
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None, ...])

        outputs = self.ort_session.run(None, {self.ort_input_name: blob})[0].astype(np.float32)
        scale_x = w / float(self.img_size)
        scale_y = h / float(self.img_size)
        detections: List[Detection] = []

        # Формат YOLO26 (end-to-end без NMS): (1, 300, 6)
        if outputs.ndim == 3 and outputs.shape[2] == 6:
            for x1, y1, x2, y2, conf, cls_id in outputs[0]:
                if conf < self.conf_threshold:
                    continue
                detections.append((
                    int(cls_id),
                    float(conf),
                    float(x1 * scale_x),
                    float(y1 * scale_y),
                    float(x2 * scale_x),
                    float(y2 * scale_y),
                ))
        # Резервный формат YOLO11/v8: (1, 4 + num_classes, 8400)
        elif outputs.ndim == 3:
            preds = outputs[0].T
            scores_all = preds[:, 4:]
            cls_ids = np.argmax(scores_all, axis=1)
            confs = scores_all[np.arange(len(preds)), cls_ids]
            mask = confs >= self.conf_threshold

            if np.any(mask):
                filtered_boxes = preds[mask, :4]
                filtered_confs = confs[mask]
                filtered_cls = cls_ids[mask]

                xywh_list = [
                    [float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)]
                    for cx, cy, bw, bh in filtered_boxes
                ]
                indices = cv2.dnn.NMSBoxes(xywh_list, filtered_confs.tolist(), self.conf_threshold, self.iou_threshold)
                if len(indices) > 0:
                    for i in np.array(indices).flatten():
                        bx, by, bw, bh = xywh_list[i]
                        detections.append((
                            int(filtered_cls[i]),
                            float(filtered_confs[i]),
                            bx * scale_x,
                            by * scale_y,
                            (bx + bw) * scale_x,
                            (by + bh) * scale_y,
                        ))

        return detections

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        if self.ort_session is not None:
            return self._predict_onnx(frame_bgr)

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