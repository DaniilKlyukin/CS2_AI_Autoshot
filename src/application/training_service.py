import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

try:
    import onnxruntime as ort
except ImportError:
    ort = None

if ort is not None and not hasattr(ort.InferenceSession, "is_webgpu_graph_capture_enabled"):
    ort.InferenceSession.is_webgpu_graph_capture_enabled = lambda self: False

from src.domain.models import TrainConfig


class TrainingService:
    def __init__(self, train_cfg: TrainConfig, model_img_size: int = 640):
        self.train_cfg = train_cfg
        self.model_img_size = model_img_size

    @property
    def cuda_available(self) -> bool:
        return torch.cuda.is_available()

    @property
    def cuda_device_text(self) -> str:
        if torch.cuda.is_available():
            return f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
        return "CPU (CUDA не найдена — для обучения лучше Google Colab!)"

    def train(self, epochs: int, batch: int, base_model: str, data_yaml: str, on_done=None) -> str:
        device = 0 if torch.cuda.is_available() else "cpu"
        data_yaml_abs = str(Path(data_yaml).resolve())

        model = YOLO(base_model)
        results = model.train(
            data=data_yaml_abs,
            epochs=epochs,
            imgsz=self.model_img_size,
            batch=batch,
            device=device,
            patience=25,
            save=True,
            project=self.train_cfg.project,
            name=self.train_cfg.name,
            exist_ok=True,
            fliplr=0.5,
            flipud=0.0,
            degrees=0.0,
            mosaic=1.0,
            mixup=0.1,
            scale=0.5,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.4,
            close_mosaic=15,
        )

        best_weights = Path(results.save_dir) / "weights" / "best.pt"
        target = ""
        if best_weights.exists():
            target_dir = Path("models")
            target_dir.mkdir(exist_ok=True)
            target = str(target_dir / "best.pt")
            shutil.copy2(best_weights, target)

        if on_done:
            on_done()
        return target

    def export(self, weights: str, fmt: str) -> str:
        has_cuda = torch.cuda.is_available()

        if fmt == "auto":
            if has_cuda:
                try:
                    import tensorrt  # noqa: F401
                    target_fmt = "engine"
                except ImportError:
                    target_fmt = "onnx"
            else:
                target_fmt = "onnx"
        else:
            target_fmt = fmt

        if target_fmt == "engine" and not has_cuda:
            raise RuntimeError("TensorRT (.engine) доступен только на NVIDIA с CUDA.")

        device = 0 if has_cuda else "cpu"
        use_half = (target_fmt == "engine") and has_cuda

        model = YOLO(weights)
        exported_path = Path(
            model.export(
                format=target_fmt,
                imgsz=self.model_img_size,
                half=use_half,
                simplify=True,
                device=device,
            )
        )

        target_dir = Path("models")
        target_dir.mkdir(exist_ok=True)
        target = target_dir / exported_path.name

        if exported_path.resolve() != target.resolve():
            shutil.move(str(exported_path), str(target))

        return str(target)
