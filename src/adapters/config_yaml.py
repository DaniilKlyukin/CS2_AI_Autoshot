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


_SECTION_KEY_ALIASES = {
    "autoshot": {
        "shoot_cooldown": "activate_cooldown",
        "aim_zone": "focus_zone",
        "default_enemy_class": "default_target_class",
    },
    "aim": {
        "fov_radius": "scan_radius",
        "aim_zone": "focus_zone",
        "auto_fire": "auto_activate",
    },
    "hotkeys": {
        "toggle_autoshot": "toggle_assist",
        "hold_trigger": "hold_activate",
    },
}


def _migrate_section(raw: dict, aliases: dict) -> dict:
    migrated = dict(raw)
    for old_key, new_key in aliases.items():
        if new_key not in migrated and old_key in migrated:
            migrated[new_key] = migrated[old_key]
        migrated.pop(old_key, None)
    return migrated


def _build_cfg(raw: dict) -> AppConfig:
    return AppConfig(
        capture=CaptureConfig(**(raw.get("capture") or {})),
        model=ModelConfig(**(raw.get("model") or {})),
        autoshot=TargetAssistConfig(
            **_migrate_section(raw.get("autoshot") or {}, _SECTION_KEY_ALIASES["autoshot"])
        ),
        aim=FocusConfig(
            **_migrate_section(raw.get("aim") or {}, _SECTION_KEY_ALIASES["aim"])
        ),
        recorder=RecorderConfig(**(raw.get("recorder") or {})),
        hotkeys=HotkeysConfig(
            **_migrate_section(raw.get("hotkeys") or {}, _SECTION_KEY_ALIASES["hotkeys"])
        ),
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
