import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO


class Recognizer:
    def __init__(self, img_size: int = 512, conf_threshold: float = 0.45):
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.model = None
        self.has_cuda = torch.cuda.is_available()
        self.device = 0 if self.has_cuda else "cpu"

        # Классы YOLO: 0 - CT, 1 - T (фон в YOLO размечать не нужно)
        self.class_names = {0: "CT", 1: "T"}
        self.class_colors_bgr = {
            0: (255, 100, 0),  # Синий для CT
            1: (0, 60, 255),   # Красный для T
        }

    def train_model(
        self,
        data_yaml: str = "dataset/data.yaml",
        base_model: str = "yolo26s.pt",  # Можно заменить на "yolo11s.pt" для сравнения
        epochs: int = 100,
        batch: int = 16,
    ):
        """
        Обучение модели с параметрами, оптимизированными под далёких врагов в CS.
        """
        self.model = YOLO(base_model)

        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=self.img_size,
            batch=batch,          # Если не хватает VRAM, поставьте 8 или -1 (auto)
            device=self.device,
            patience=20,          # Ранняя остановка, если метрика не растёт 20 эпох
            save=True,
            project="runs/cs_detect",
            name="exp",
            # --- Аугментации, правильные для шутера ---
            fliplr=0.5,           # Горизонтальное отражение (лево/право) — полезно
            flipud=0.0,           # ОТКЛЮЧЕНО: игроки не ходят вверх ногами
            degrees=0.0,          # ОТКЛЮЧЕНО: нет поворотов на 90/180/270
            mosaic=1.0,           # Склейка 4 картинок — отлично учит видеть мелкие объекты
            mixup=0.1,            # Лёгкое смешивание — защищает от переобучения
            scale=0.5,            # Случайный зум — учит видеть врагов и вблизи, и вдалеке
            hsv_h=0.015,          # Лёгкий сдвиг оттенка
            hsv_s=0.4,            # Насыщенность (разные карты)
            hsv_v=0.4,            # Яркость (тени / солнечные места)
            close_mosaic=10,      # Последние 10 эпох дообучаем на чистых картинках без mosaic
        )
        return results

    def export_model(self, weights_path: str, fmt: str = "engine"):
        """
        Экспорт обученной модели в TensorRT ('engine') для NVIDIA GPU
        или в 'onnx' для максимального FPS.
        """
        model = YOLO(weights_path)
        exported_path = model.export(
            format=fmt,
            imgsz=self.img_size,
            half=self.has_cuda,
            device=self.device,
        )
        print(f"Модель экспортирована: {exported_path}")
        return exported_path

    def load_model(self, model_path: str):
        """Загружает .pt, .onnx или .engine модель."""
        self.model = YOLO(model_path, task="detect")
        # Прогрев модели (первый вызов всегда долгий)
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.predict(dummy)

    def predict(self, frame_bgr: np.ndarray):
        """
        Принимает BGR-картинку.
        Возвращает список детекций: [(cls_id, conf, x1, y1, x2, y2), ...]
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена!")

        # half=True (FP16) сильно ускоряет инференс на GPU
        use_half = self.has_cuda and not str(self.model.ckpt_path).endswith(".onnx")

        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.img_size,
            conf=self.conf_threshold,
            iou=0.45,
            device=self.device,
            half=use_half,
            verbose=False,
        )

        detections = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                detections.append((int(cls_id), float(conf), float(x1), float(y1), float(x2), float(y2)))

        return detections

    def draw_predictions(self, frame_bgr: np.ndarray, detections, enemy_class: int, latency_ms: float):
        """Рисует рамки, прицел и задержку без блокировки потока."""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2

        # Рисуем точку прицела
        cv2.drawMarker(vis, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)

        for cls_id, conf, x1, y1, x2, y2 in detections:
            color = self.class_colors_bgr.get(cls_id, (255, 255, 255))
            thickness = 2 if cls_id == enemy_class else 1
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

            label = f"{self.class_names.get(cls_id, cls_id)} {conf:.2f}"
            cv2.putText(vis, label, (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.putText(vis, f"{latency_ms:.1f} ms | Target: {self.class_names[enemy_class]}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        return vis


# Точка входа для обучения модели
if __name__ == "__main__":
    rec = Recognizer(img_size=512)
    rec.train_model(
        data_yaml="dataset/data.yaml",
        base_model="yolo26s.pt",  # или "yolo11s.pt"
        epochs=100,
        batch=16,
    )
    # После обучения лучшая модель будет в runs/cs_detect/exp/weights/best.pt
    # Для максимальной скорости можно сразу экспортировать в TensorRT (если NVIDIA GPU):
    # rec.export_model("runs/cs_detect/exp/weights/best.pt", fmt="engine")