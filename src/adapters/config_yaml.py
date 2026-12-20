from dataclasses import asdict
from pathlib import Path
import yaml

from src.domain.models import (
    AppConfig,
    AutoshotConfig,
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
        capture=CaptureConfig(**raw.get("capture", {})),
        model=ModelConfig(**raw.get("model", {})),
        autoshot=AutoshotConfig(**raw.get("autoshot", {})),
        recorder=RecorderConfig(**raw.get("recorder", {})),
        hotkeys=HotkeysConfig(**raw.get("hotkeys", {})),
        ui=UiConfig(**raw.get("ui", {})),
        sound_radar=SoundRadarConfig(**(raw.get("sound_radar") or {})),
        train=TrainConfig(**raw.get("train", {})),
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
