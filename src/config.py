from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class CaptureConfig:
    fov_crop_ratio: float = 0.4444
    fixed_crop_size: Optional[int] = None
    use_dxcam: bool = True
    raw_captures_dir: str = "dataset/raw_captures"


@dataclass
class ModelConfig:
    weights_path: str = "auto"
    img_size: int = 640
    conf_threshold: float = 0.45
    iou_threshold: float = 0.45


@dataclass
class AutoshotConfig:
    shoot_cooldown: float = 0.12
    key_press_delay: float = 0.45
    hitbox_shrink_x: float = 0.12
    hitbox_shrink_y: float = 0.04
    min_width_for_shrink: int = 18
    aim_zone: str = "torso"
    stop_on_move: bool = False
    confirm_frames: int = 2
    default_enemy_class: int = 0
    sounds_dir: str = "assets/sounds"


@dataclass
class RecorderConfig:
    output_dir: str = "dataset/raw_session"
    mode: str = "ct"
    interval_sec: float = 0.5
    image_format: str = "jpg"
    image_quality: int = 92


@dataclass
class HotkeysConfig:
    screenshot: str = "f1"
    toggle_autoshot: str = "f2"
    switch_enemy: str = "f3"
    hold_trigger: str = "f4"
    toggle_debug: str = "f5"
    toggle_hud: str = "f6"
    toggle_panel: str = "f7"
    toggle_record: str = "f8"
    switch_record_mode: str = "f9"
    toggle_radar: str = "f10"


@dataclass
class SoundRadarConfig:
    enabled: bool = True
    shape_mode: str = "auto"
    size: int = 200
    sectors: int = 8
    sensitivity: float = 2.5
    noise_floor: float = 0.008
    decay: float = 0.84
    opacity: float = 0.85
    ignore_own_shots: bool = True
    own_shot_mute_ms: int = 250
    x: int = 20
    y: int = 260


@dataclass
class UiConfig:
    hud_visible: bool = True
    hud_x: int = 20
    hud_y: int = 20
    hud_opacity: float = 0.85
    x_anylabeling_path: str = ""


@dataclass
class TrainConfig:
    data_yaml: str = "dataset/data.yaml"
    base_model: str = "yolo26s.pt"
    epochs: int = 120
    batch: int = 16
    project: str = "runs/cs_detect"
    name: str = "yolo26s_640"


@dataclass
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    autoshot: AutoshotConfig = field(default_factory=AutoshotConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    sound_radar: SoundRadarConfig = field(default_factory=SoundRadarConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str = "config.yaml") -> AppConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        capture=CaptureConfig(**raw.get("capture", {})),
        model=ModelConfig(**raw.get("model", {})),
        autoshot=AutoshotConfig(**raw.get("autoshot", {})),
        recorder=RecorderConfig(**raw.get("recorder", {})),
        hotkeys=HotkeysConfig(**raw.get("hotkeys", {})),
        ui=UiConfig(**raw.get("ui", {})),
        sound_radar=SoundRadarConfig(**(raw.get("sound_radar") or {})),
        train=TrainConfig(**raw.get("train", {})),
    )


def save_config(cfg: AppConfig, path: str = "config.yaml") -> None:
    with open(Path(path), "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)