from dataclasses import asdict
from pathlib import Path
import yaml

from src.domain.models import (
    FocusConfig,
    AppConfig,
    TargetAssistConfig,
    CaptureConfig,
    HotkeysConfig,
    ModelConfig,
    RecorderConfig,
    SoundRadarConfig,
    TrainConfig,
    UiConfig,
)


def _build_cfg(raw: dict) -> AppConfig:
    return AppConfig(
        capture=CaptureConfig(**(raw.get("capture") or {})),
        model=ModelConfig(**(raw.get("model") or {})),
        autoshot=TargetAssistConfig(**(raw.get("autoshot") or {})),
    aim=FocusConfig(**(raw.get("aim") or {})),

        recorder=RecorderConfig(**(raw.get("recorder") or {})),
        hotkeys=HotkeysConfig(**(raw.get("hotkeys") or {})),
        ui=UiConfig(**(raw.get("ui") or {})),
        sound_radar=SoundRadarConfig(**(raw.get("sound_radar") or {})),
        train=TrainConfig(**(raw.get("train") or {})),
    )


def load_config(path: str = "config.yaml") -> AppConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return _build_cfg(raw)


def save_config(cfg: AppConfig, path: str = "config.yaml") -> None:
    with open(Path(path), "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)
