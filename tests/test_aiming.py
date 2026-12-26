import math

from src.domain.aiming import AimController
from src.domain.models import AimConfig


def _det(cls, conf, x1, y1, x2, y2):
    return (cls, conf, x1, y1, x2, y2)


def test_disabled_returns_none():
    cfg = AimConfig(enabled=False)
    ctrl = AimController(cfg)
    det = _det(0, 0.9, 300, 300, 340, 420)
    assert ctrl.compute_step([det], 640, 0) is None


def test_confirm_frames_blocks_single_detection():
    cfg = AimConfig(enabled=True, confirm_frames=2, fov_radius=200,
                    smooth=1.0, deadzone_px=0)
    ctrl = AimController(cfg)
    det = _det(0, 0.9, 300, 100, 340, 220)  # хитбокс ty = 100 + 0.16*120 = 119.2
    # первый кадр — confirm = 1 < 2 → шаг 0
    step = ctrl.compute_step([det], 640, 0, dt=1 / 60)
    assert step == (0.0, 0.0)
    # второй кадр — confirm = 2 → двигаемся вверх (цель выше прицела)
    step = ctrl.compute_step([det], 640, 0, dt=1 / 60)
    assert step is not None
    assert abs(step[0]) < 20
    assert step[1] < 0


def test_target_outside_fov_ignored():
    cfg = AimConfig(enabled=True, fov_radius=50, confirm_frames=1)
    ctrl = AimController(cfg)
    # бокс далеко от центра (320, 320) — центр (600, 600)
    det = _det(0, 0.9, 580, 580, 620, 620)
    step = ctrl.compute_step([det], 640, 0)
    assert step == (0.0, 0.0) or step is None


def test_max_step_limited():
    cfg = AimConfig(
        enabled=True, fov_radius=200, confirm_frames=1,
        smooth=1.0, max_step_ratio=0.1, deadzone_px=0,
    )
    ctrl = AimController(cfg)
    # цель далеко в FOV, но шаг ограничен 200*0.1 = 20px
    det = _det(0, 0.9, 450, 450, 490, 620)
    step = ctrl.compute_step([det], 640, 0, dt=1 / 60)
    assert step is not None
    assert math.hypot(step[0], step[1]) <= 20.5  # +0.5 на округление EMA


def test_hysteresis_keeps_current_target():
    cfg = AimConfig(
        enabled=True, fov_radius=250, confirm_frames=1,
        hysteresis_ratio=1.30, smooth=1.0, deadzone_px=0,
    )
    ctrl = AimController(cfg)
    # две цели: A чуть левее центра, B чуть правее
    a = _det(0, 0.9, 280, 280, 310, 400)  # центр x=295
    b = _det(0, 0.9, 330, 280, 360, 400)  # центр x=345
    # первый кадр: выбирается ближайшая (A)
    ctrl.compute_step([a, b], 640, 0)
    assert ctrl._target is not None
    initial_x = ctrl._target.tx
    # второй кадр: A чуть сдвинулась, B — на месте
    a2 = _det(0, 0.9, 290, 280, 320, 400)  # x=305
    ctrl.compute_step([a2, b], 640, 0)
    # не должны переключиться на B (если A осталась в допуске)
    assert abs(ctrl._target.tx - 305) < 5 or abs(ctrl._target.tx - 295) < 5


def test_confirm_frames_default_works():
    # дефолтный AimConfig с новыми полями не падает
    cfg = AimConfig(enabled=True)
    ctrl = AimController(cfg)
    det = _det(0, 0.9, 300, 300, 340, 420)
    ctrl.compute_step([det], 640, 0)
    assert True
