import math

import pytest

from src.domain.focusing import FocusController, _Target
from src.domain.models import FocusConfig


def det(cls_id=0, conf=0.9, x1=300, y1=280, x2=340, y2=360):
    return (cls_id, conf, x1, y1, x2, y2)


def make_cfg(**kw):
    base = dict(
        enabled=True, scan_radius=150.0, smooth=0.25, speed_scale=1.0,
        focus_zone="head", auto_activate=True, confirm_frames=1,
        deadzone_px=1.5, max_step_ratio=0.15, hysteresis_ratio=1.25,
    )
    base.update(kw)
    return FocusConfig(**base)


def test_disabled_returns_none():
    ctrl = FocusController(make_cfg(enabled=False))
    assert ctrl.compute_step([det()], 640, 0) is None


def test_empty_detections_decay_from_zero():
    ctrl = FocusController(make_cfg(confirm_frames=1))
    assert ctrl.compute_step([], 640, 0) == (0.0, 0.0)
    assert ctrl._smooth_x == 0.0 and ctrl._smooth_y == 0.0
    assert ctrl._has_smooth is False


def test_decay_reduces_smooth_until_zero():
    ctrl = FocusController(make_cfg(confirm_frames=1))
    ctrl._smooth_x = 100.0
    ctrl._smooth_y = 100.0
    ctrl._has_smooth = True
    out = ctrl.compute_step([], 640, 0)
    assert out == pytest.approx((70.0, 70.0))
    assert ctrl._smooth_x == pytest.approx(70.0)
    for _ in range(25):
        ctrl.compute_step([], 640, 0)
    assert ctrl._smooth_x == 0.0 and ctrl._smooth_y == 0.0
    assert ctrl._has_smooth is False


def test_reset_clears_all_state():
    ctrl = FocusController(make_cfg())
    ctrl._target = _Target(1, 2, 3, 4)
    ctrl._smooth_x = ctrl._smooth_y = 5.0
    ctrl._tgt_sx = ctrl._tgt_sy = 7.0
    ctrl._has_smooth = True
    ctrl._confirm = 3
    ctrl.reset()
    assert ctrl._target is None
    assert ctrl._smooth_x == 0.0 and ctrl._smooth_y == 0.0
    assert ctrl._tgt_sx == 0.0 and ctrl._tgt_sy == 0.0
    assert ctrl._has_smooth is False
    assert ctrl._confirm == 0


def test_class_filter_and_minus_one():
    ctrl = FocusController(make_cfg())
    d1 = det(cls_id=1, x1=310, y1=310, x2=330, y2=330)
    assert ctrl.pick([d1], 0, 320, 320) is None
    assert ctrl.pick([d1], 1, 320, 320) is not None
    assert ctrl.pick([d1], -1, 320, 320) is not None


def test_fov_uses_box_center_not_aim_point():
    ctrl = FocusController(make_cfg(scan_radius=50.0, focus_zone="head"))
    d = det(x1=300, y1=350, x2=340, y2=450)
    assert ctrl.pick([d], 0, 320, 320) is None
    d2 = det(x1=300, y1=300, x2=340, y2=380)
    assert ctrl.pick([d2], 0, 320, 320) is not None


def test_hysteresis_keeps_current_target():
    ctrl = FocusController(make_cfg(scan_radius=300.0, hysteresis_ratio=1.25))
    a = det(x1=80, y1=300, x2=120, y2=380)
    b = det(x1=300, y1=100, x2=340, y2=180)
    ctrl._target = _Target(tx=100.0, ty=312.8, w=40.0, h=80.0)
    picked = ctrl.pick([a, b], 0, 320, 320)
    assert picked is not None
    assert picked.tx == pytest.approx(100.0)
    assert picked.ty == pytest.approx(312.8)


def test_hysteresis_breaks_when_current_target_too_worse():
    ctrl = FocusController(make_cfg(scan_radius=300.0, hysteresis_ratio=1.25))
    a = det(x1=80, y1=300, x2=120, y2=380)
    b = det(x1=300, y1=310, x2=340, y2=390)
    ctrl._target = _Target(tx=100.0, ty=312.8, w=40.0, h=80.0)
    picked = ctrl.pick([a, b], 0, 320, 320)
    assert picked is not None
    assert picked.tx == pytest.approx(320.0)


@pytest.mark.parametrize("zone,expected_ty", [
    ("head", 280 + 80 * 0.16),
    ("torso", 280 + 80 * 0.35),
    ("full", (280 + 360) / 2.0),
])
def test_aim_point_zones(zone, expected_ty):
    ctrl = FocusController(make_cfg(focus_zone=zone))
    tx, ty = ctrl._aim_point(300, 280, 340, 360)
    assert tx == pytest.approx(320.0)
    assert ty == pytest.approx(expected_ty)


def test_confirm_frames_blocks_first_frame():
    ctrl = FocusController(make_cfg(confirm_frames=2))
    d = det()
    s1 = ctrl.compute_step([d], 640, 0)
    assert s1 == (0.0, 0.0)
    assert ctrl._confirm == 1
    assert ctrl._target is None
    s2 = ctrl.compute_step([d], 640, 0)
    assert s2 != (0.0, 0.0)
    assert ctrl._confirm == 2
    assert ctrl._target is not None


def test_confirm_not_reset_on_target_switch_documents_bug():
    ctrl = FocusController(make_cfg(confirm_frames=2, scan_radius=300.0))
    a = det(x1=300, y1=280, x2=340, y2=360)
    ctrl.compute_step([a], 640, 0)
    ctrl.compute_step([a], 640, 0)
    assert ctrl._confirm == 2

    b = det(x1=500, y1=280, x2=540, y2=360)
    step = ctrl.compute_step([b], 640, 0)
    assert step != (0.0, 0.0)


def test_deadzone_zeroes_small_offset():
    ctrl = FocusController(make_cfg(deadzone_px=5.0, focus_zone="torso"))
    d = det(x1=300, y1=318, x2=340, y2=328)
    out = ctrl.compute_step([d], 640, 0)
    assert out == (0.0, 0.0)
    assert ctrl._smooth_x == 0.0 and ctrl._smooth_y == 0.0


def test_max_step_is_clamped():
    ctrl = FocusController(make_cfg(
        scan_radius=300.0, max_step_ratio=0.1, confirm_frames=1, focus_zone="head",
    ))
    d = det(x1=300, y1=500, x2=340, y2=580)
    step = ctrl.compute_step([d], 640, 0)
    assert step == pytest.approx((0.0, 7.5))
    assert step[1] < 48.0


def test_velocity_extrapolation_moves_ahead():
    ctrl = FocusController(make_cfg(confirm_frames=1, deadzone_px=0.0))
    d1 = det(x1=300, y1=280, x2=340, y2=360)
    ctrl.compute_step([d1], 640, 0, dt=1.0 / 60.0)
    d2 = det(x1=310, y1=280, x2=350, y2=360)
    ctrl.compute_step([d2], 640, 0, dt=1.0 / 60.0)
    assert ctrl._target.vx == pytest.approx(210.0)
    assert ctrl._tgt_sx == pytest.approx(323.525, rel=1e-3)


def test_decay_does_not_apply_speed_scale_documents_inconsistency():
    ctrl = FocusController(make_cfg(speed_scale=2.0, confirm_frames=1))
    ctrl._smooth_x = 100.0
    ctrl._smooth_y = 0.0
    out = ctrl.compute_step([], 640, 0)
    assert out == pytest.approx((70.0, 0.0))


def test_select_target_wrapper():
    cfg = make_cfg(focus_zone="head")
    d = det(x1=300, y1=280, x2=340, y2=360)
    out = select_target([d], 640, 0, cfg)
    assert out is not None
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(-27.2)


def test_compute_focus_step_wrapper():
    cfg = make_cfg(confirm_frames=1)
    d = det()
    out = compute_focus_step([d], 640, 0, cfg, dt=1.0 / 60.0)
    assert out is not None and out != (0.0, 0.0)
