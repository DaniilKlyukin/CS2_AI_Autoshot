import math

import pytest

from src.domain.focusing import (
    FocusController,
    _Target,
    compensate_detections,
    compute_focus_step,
    select_target,
    shift_detections,
)
from src.domain.models import FocusConfig


def det(cls_id=0, conf=0.9, x1=300, y1=280, x2=340, y2=360):
    return (cls_id, conf, x1, y1, x2, y2)


def make_cfg(**kw):
    base = dict(
        enabled=True, scan_radius=150.0, smooth=0.25, speed_scale=1.0,
        focus_zone="head", auto_activate=True, confirm_frames=1,
        deadzone_px=1.5, max_step_ratio=0.15, hysteresis_ratio=1.25,
        view_gain=1.0, latency_frames=0, max_lost_frames=2,
        filter_alpha=0.45, integer_steps=True, auto_calibrate_gain=False,
    )
    base.update(kw)
    return FocusConfig(**base)


def test_disabled_returns_none():
    ctrl = FocusController(make_cfg(enabled=False))
    assert ctrl.compute_step([det()], 640, 0) is None
    ctrl.reset()
    assert ctrl._target is None


def test_empty_detections_decays_to_zero():
    ctrl = FocusController(make_cfg(confirm_frames=1))
    assert ctrl.compute_step([], 640, 0) == (0.0, 0.0)
    assert ctrl._last_out_x == 0.0 and ctrl._last_out_y == 0.0


def test_decay_reduces_last_out_until_zero():
    ctrl = FocusController(make_cfg(confirm_frames=1, integer_steps=False))
    ctrl._last_out_x = 10.0
    ctrl._last_out_y = 0.0
    out = ctrl.compute_step([], 640, 0)
    assert out == pytest.approx((7.0, 0.0))
    assert ctrl._last_out_x == pytest.approx(7.0)
    for _ in range(20):
        ctrl.compute_step([], 640, 0)
    assert ctrl._last_out_x == 0.0 and ctrl._last_out_y == 0.0


def test_reset_clears_all_state():
    ctrl = FocusController(make_cfg())
    ctrl._target = _Target(1, 2, 3, 4)
    ctrl._tgt_sx = ctrl._tgt_sy = 7.0
    ctrl._vx = ctrl._vy = 5.0
    ctrl._has_smooth = True
    ctrl._confirm = 3
    ctrl._last_out_x = ctrl._last_out_y = 9.0
    ctrl.reset()
    assert ctrl._target is None
    assert ctrl._tgt_sx == 0.0 and ctrl._tgt_sy == 0.0
    assert ctrl._vx == 0.0 and ctrl._vy == 0.0
    assert ctrl._has_smooth is False
    assert ctrl._confirm == 0
    assert ctrl._last_out_x == 0.0 and ctrl._last_out_y == 0.0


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
    assert ctrl._target is not None
    s2 = ctrl.compute_step([d], 640, 0)
    assert s2 != (0.0, 0.0)
    assert ctrl._confirm == 2


def test_confirm_reset_on_target_switch():
    ctrl = FocusController(make_cfg(confirm_frames=2, scan_radius=300.0))
    a = det(x1=300, y1=280, x2=340, y2=360)
    ctrl.compute_step([a], 640, 0)
    ctrl.compute_step([a], 640, 0)
    assert ctrl._confirm == 2

    b = det(x1=500, y1=280, x2=540, y2=360)
    # Смена цели сбрасывает confirm, первый кадр после переключения — «ноль»
    step = ctrl.compute_step([b], 640, 0)
    assert step == (0.0, 0.0)
    assert ctrl._confirm == 1
    # Второй кадр подтверждён — пошла инерция
    step2 = ctrl.compute_step([b], 640, 0)
    assert step2 != (0.0, 0.0)


def test_deadzone_zeroes_small_offset():
    ctrl = FocusController(make_cfg(deadzone_px=5.0, focus_zone="torso"))
    d = det(x1=300, y1=318, x2=340, y2=328)
    out = ctrl.compute_step([d], 640, 0)
    assert out == (0.0, 0.0)


def test_max_step_is_clamped():
    ctrl = FocusController(make_cfg(
        scan_radius=300.0, max_step_ratio=0.1, confirm_frames=1, focus_zone="head",
        deadzone_px=0.0, smooth=1.0,
    ))
    d = det(x1=300, y1=500, x2=340, y2=580)
    step = ctrl.compute_step([d], 640, 0)
    # eff_gain = 1.0 (smooth=1.0), clamped to max_step_px=30, view_gain=1.0
    assert step == pytest.approx((0.0, 30.0))


def test_integer_steps_accumulator():
    ctrl = FocusController(make_cfg(
        confirm_frames=1, deadzone_px=0.0, smooth=1.0, view_gain=1.0,
        scan_radius=300.0, integer_steps=True,
    ))
    # Fixed fractional offset 0.6 px/frame -> first output rounds to 1
    d = det(x1=320, y1=320, x2=322, y2=322)  # centre ~321, offset +1 from cx
    steps = []
    for _ in range(6):
        s = ctrl.compute_step([d], 640, 0)
        steps.append(s)
    outs = [round(s[0]) for s in steps if s]
    assert any(o != 0 for o in outs), outs


def test_view_gain_divides_step():
    cfg_vg2 = make_cfg(confirm_frames=1, deadzone_px=0.0, smooth=1.0, view_gain=2.0, scan_radius=300.0)
    ctrl = FocusController(cfg_vg2)
    d = det(x1=325, y1=319, x2=327, y2=323)  # aim-центр ~326, смещение +6 px от cx
    step = ctrl.compute_step([d], 640, 0)
    # 6 px / view_gain 2.0 = 3 move units
    assert step == pytest.approx((3.0, 0.0))


def test_latency_compensation_moves_ahead():
    ctrl = FocusController(make_cfg(
        confirm_frames=1, deadzone_px=0.0, smooth=1.0, view_gain=1.0,
        scan_radius=300.0, latency_frames=1,
    ))
    d1 = det(x1=330, y1=300, x2=340, y2=340)  # цель правее центра, движется вправо
    ctrl.compute_step([d1], 640, 0, dt=1.0 / 60.0)
    d2 = det(x1=340, y1=300, x2=350, y2=340)  # цель сдвинулась ещё на +10 px
    step = ctrl.compute_step([d2], 640, 0, dt=1.0 / 60.0)
    assert step is not None and step[0] > 0


def test_estimated_view_gain_none_when_insufficient():
    ctrl = FocusController(make_cfg())
    assert ctrl.estimated_view_gain is None


def test_report_actual_move_updates_queue():
    ctrl = FocusController(make_cfg(confirm_frames=1, latency_frames=1))
    d = det(x1=330, y1=320, x2=332, y2=322)
    ctrl.compute_step([d], 640, 0)
    ctrl.report_actual_move(5.0, 0.0)
    assert ctrl._last_out_x == pytest.approx(5.0)


def test_lost_frames_grace_period():
    ctrl = FocusController(make_cfg(
        confirm_frames=1, deadzone_px=0.0, smooth=1.0, view_gain=1.0,
        scan_radius=300.0, max_lost_frames=2,
    ))
    d = det(x1=330, y1=320, x2=332, y2=322)
    s1 = ctrl.compute_step([d], 640, 0)
    assert s1 != (0.0, 0.0)
    # Detection missing for one frame -> grace decay continues, not full reset
    s2 = ctrl.compute_step([], 640, 0)
    assert ctrl._target is not None
    assert ctrl._lost_frames == 1


def test_target_velocity_property():
    ctrl = FocusController(make_cfg())
    assert ctrl.target_velocity == (0.0, 0.0)


def test_select_target_wrapper():
    cfg = make_cfg(focus_zone="head", confirm_frames=1)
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


def test_shift_detections_moves_boxes():
    d = det()
    out = shift_detections([d], 10.0, -5.0)
    assert out[0][2:] == pytest.approx((310.0, 275.0, 350.0, 355.0))
    assert out[0][:2] == d[:2]


def test_compensate_detections_uses_view_gain():
    d = det(x1=300, y1=280, x2=340, y2=360)
    out = compensate_detections([d], 4.0, -2.0, 2.5)
    assert out[0][2:] == pytest.approx((290.0, 285.0, 330.0, 365.0))


def test_manual_comp_keeps_target_across_camera_jump():
    ctrl = FocusController(make_cfg(confirm_frames=2, scan_radius=300.0))
    d1 = det(x1=310, y1=280, x2=350, y2=360)
    assert ctrl.compute_step([d1], 640, 0, dt=1.0 / 60.0) == (0.0, 0.0)

    shifted = compensate_detections([d1], 200.0, 0.0, 1.0)
    step = ctrl.compute_step(
        shifted, 640, 0, dt=1.0 / 60.0, manual_mx=200.0, manual_my=0.0
    )
    assert step != (0.0, 0.0)
    assert ctrl._confirm == 2


def test_without_manual_comp_camera_jump_is_treated_as_new_target():
    ctrl = FocusController(make_cfg(confirm_frames=2, scan_radius=300.0))
    d1 = det(x1=310, y1=280, x2=350, y2=360)
    ctrl.compute_step([d1], 640, 0, dt=1.0 / 60.0)

    shifted = compensate_detections([d1], 200.0, 0.0, 1.0)
    step = ctrl.compute_step(shifted, 640, 0, dt=1.0 / 60.0)
    assert step == (0.0, 0.0)
    assert ctrl._confirm == 1
