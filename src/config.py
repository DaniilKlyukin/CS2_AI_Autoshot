from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class CaptureConfig:
    fov_crop_ratio: float
    fixed_crop_size: Optional[int]
    use_dxcam: bool
    raw_captures_dir: str


@dataclass
class ModelConfig:
    weights_path: str
    img_size: int
    conf_threshold: float
    iou_threshold: float


@dataclass
class AutoshotConfig:
    shoot_cooldown: float
    key_press_delay: float
    hitbox_shrink_x: float
    hitbox_shrink_y: float
    min_width_for_shrink: int
    default_enemy_class: int
    sounds_dir: str


@dataclass
class TrainConfig:
    data_yaml: str
    base_model: str
    epochs: int
    batch: int
    project: str
    name: str


@dataclass
class AppConfig:
    capture: CaptureConfig
    model: ModelConfig
    autoshot: AutoshotConfig
    train: TrainConfig


def load_config(path: str = "config.yaml") -> AppConfig:
    with open(Path(path), "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return AppConfig(
        capture=CaptureConfig(**raw["capture"]),
        model=ModelConfig(**raw["model"]),
        autoshot=AutoshotConfig(**raw["autoshot"]),
        train=TrainConfig(**raw["train"]),
    )