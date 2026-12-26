from src.domain.models import TargetAssistConfig
from src.domain.targeting import is_center_on_target


def Det(cls: int, conf: float, x1: float, y1: float, x2: float, y2: float):
    return (cls, conf, x1, y1, x2, y2)


def cfg(focus_zone: str = "torso", shrink_x: float = 0.12, shrink_y: float = 0.04, min_w: int = 18) -> TargetAssistConfig:
    return TargetAssistConfig(
        focus_zone=focus_zone,
        hitbox_shrink_x=shrink_x,
        hitbox_shrink_y=shrink_y,
        min_width_for_shrink=min_w,
    )


def test_centered_torso_hit():
    detections = [Det(0, 0.9, 300.0, 300.0, 340.0, 340.0)]
    assert is_center_on_target(detections, 640, 0, cfg()) is True


def test_off_center_miss():
    detections = [Det(0, 0.9, 100.0, 100.0, 200.0, 200.0)]
    assert is_center_on_target(detections, 640, 0, cfg()) is False


def test_wrong_class_ignored():
    detections = [Det(1, 0.9, 300.0, 300.0, 340.0, 340.0)]
    assert is_center_on_target(detections, 640, 0, cfg()) is False


def test_empty_detections():
    assert is_center_on_target([], 640, 0, cfg()) is False


def test_torso_shrink_large_box_still_hit():
    detections = [Det(0, 0.9, 270.0, 250.0, 370.0, 360.0)]
    assert is_center_on_target(detections, 640, 0, cfg()) is True


def test_head_zone_hit():
    detections = [Det(0, 0.9, 300.0, 300.0, 340.0, 400.0)]
    assert is_center_on_target(detections, 640, 0, cfg(focus_zone="head")) is True


def test_head_zone_miss_below():
    detections = [Det(0, 0.9, 300.0, 270.0, 340.0, 370.0)]
    assert is_center_on_target(detections, 640, 0, cfg(focus_zone="head")) is False


def test_full_zone_no_shrink():
    detections = [Det(0, 0.9, 310.0, 310.0, 330.0, 330.0)]
    assert is_center_on_target(detections, 640, 0, cfg(focus_zone="full")) is True
