from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.domain.tracking import Track


Detection = Tuple[int, float, float, float, float, float]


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
class TargetAssistConfig:
    activate_cooldown: float = 0.12
    key_press_delay: float = 0.45
    hitbox_shrink_x: float = 0.12
    hitbox_shrink_y: float = 0.04
    min_width_for_shrink: int = 18
    focus_zone: str = "torso"
    stop_on_move: bool = False
    confirm_frames: int = 2
    default_target_class: int = 0
    sounds_dir: str = "assets/sounds"


@dataclass
class FocusConfig:
    enabled: bool = False
    scan_radius: float = 150.0
    smooth: float = 0.25
    speed_scale: float = 1.0
    focus_zone: str = "head"
    auto_activate: bool = True

    confirm_frames: int = 2
    deadzone_px: float = 1.5
    max_step_ratio: float = 0.15
    hysteresis_ratio: float = 1.25

    # Сколько crop-пикселей сдвигается на 1 единицу move_relative (mouse count)
    view_gain: float = 1.0
    # Через сколько кадров наш move_relative реально попадает в картинку:
    # 0 — уже виден на следующем кадре, 1 — через кадр (частый случай при async-захвате)
    latency_frames: int = 0
    # Сколько подряд пропущенных кадров детекции удерживать цель до полного сброса
    max_lost_frames: int = 2
    # Коэффициент сглаживания позиции α-β фильтра при 60 FPS (меньше = плавнее, больше = резче)
    filter_alpha: float = 0.45
    # Выдавать целые шаги с субпиксельным аккумулятором (убирает рассинхрон с int(move))
    integer_steps: bool = True
    # Экспериментально: автоматически подстраивать view_gain по наблюдаемому сдвигу цели
    auto_calibrate_gain: bool = False
    compensate_mouse_during_inference: bool = True


@dataclass
class RecorderConfig:
    output_dir: str = "dataset/raw_session"
    mode: str = "ct"
    interval_sec: float = 1.0
    smart_only_detected: bool = True
    save_labels_on_record: bool = True
    image_format: str = "jpg"
    image_quality: int = 92


@dataclass
class HotkeysConfig:
    screenshot: str = "f1"
    toggle_assist: str = "f2"
    switch_enemy: str = "f3"
    hold_activate: str = "f4"
    toggle_debug: str = "f5"
    toggle_hud: str = "f6"
    toggle_panel: str = "f7"
    toggle_record: str = "f8"
    switch_record_mode: str = "f9"
    toggle_radar: str = "f10"
    toggle_aim: str = "f11"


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
    autoshot: TargetAssistConfig = field(default_factory=TargetAssistConfig)
    aim: FocusConfig = field(default_factory=FocusConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    sound_radar: SoundRadarConfig = field(default_factory=SoundRadarConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


@dataclass
class EngineStatus:
    auto_check: bool
    target_class: int
    show_predictions: bool
    show_boxes: bool
    detections: List[Detection]
    recording: bool
    record_mode: str
    recorded_count: int
    hud_visible: bool
    panel_visible: bool
    model_loaded: bool
    model_info: str
    latency_ms: float
    crop_size: int
    radar_visible: bool
    focus_zone: str
    stop_on_move: bool
    trigger_held: bool = False
    tracks: List["Track"] = field(default_factory=list)
    aim_enabled: bool = False


@dataclass
class RadarSnapshot:
    levels: List[float]
    shape: str
    device_info: str
    channel_debug: str


RECORD_MODES = {
    "ct": "ct_only",
    "t": "t_only",
    "mixed": "mixed",
}

AIM_ZONES = {"torso", "head", "full"}


def asdict_flat(cfg: AppConfig) -> dict:
    return asdict(cfg)
