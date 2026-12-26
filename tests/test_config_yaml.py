from pathlib import Path

from src.adapters.config_yaml import load_config


LEGACY_CONFIG = """
autoshot:
  shoot_cooldown: 0.12
  key_press_delay: 0.45
  hitbox_shrink_x: 0.12
  hitbox_shrink_y: 0.04
  min_width_for_shrink: 18
  aim_zone: torso
  stop_on_move: true
  confirm_frames: 2
  default_enemy_class: 0
  sounds_dir: assets/sounds
aim:
  enabled: false
  fov_radius: 150.0
  smooth: 0.25
  speed_scale: 1.0
  aim_zone: head
  auto_fire: true
  confirm_frames: 2
  deadzone_px: 1.5
  max_step_ratio: 0.15
  hysteresis_ratio: 1.25
hotkeys:
  screenshot: f1
  toggle_autoshot: f2
  switch_enemy: f3
  hold_trigger: f4
  toggle_debug: f5
  toggle_hud: f6
  toggle_panel: f7
  toggle_record: f8
  switch_record_mode: f9
  toggle_radar: f10
"""


def _write_legacy_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(LEGACY_CONFIG, encoding="utf-8")
    return path


def test_loads_legacy_config_keys(tmp_path):
    cfg = load_config(str(_write_legacy_config(tmp_path)))

    assert cfg.autoshot.activate_cooldown == 0.12
    assert cfg.autoshot.focus_zone == "torso"
    assert cfg.autoshot.default_target_class == 0
    assert cfg.aim.scan_radius == 150.0
    assert cfg.aim.focus_zone == "head"
    assert cfg.aim.auto_activate is True
    assert cfg.hotkeys.toggle_assist == "f2"
    assert cfg.hotkeys.hold_activate == "f4"


def test_prefers_new_keys_over_legacy(tmp_path):
    path = _write_legacy_config(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "shoot_cooldown: 0.12",
        "activate_cooldown: 0.5\n  shoot_cooldown: 0.12",
    )
    path.write_text(text, encoding="utf-8")

    cfg = load_config(str(path))

    assert cfg.autoshot.activate_cooldown == 0.5