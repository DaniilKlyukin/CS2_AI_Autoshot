import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.domain.models import AimConfig, Detection


@dataclass
class _Target:
    tx: float
    ty: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0


class AimController:
    """Stateful аим-контроллер.

    Что решает по сравнению со stateless-функцией:
      * гистерезис: не прыгает между двумя близкими врагами;
      * confirm_frames: одиночная ложная детекция не дёргает прицел;
      * EMA-скорость + экстраполяция: компенсирует задержку детекции;
      * max_step_ratio: защита от «телепорта» прицела;
      * deadzone_px: не дрожит при микро-отклонениях;
      * EMA на целевую точку: хитбокс head/torso больше не «дышит»;
      * плавное затухание при потере цели;
      * FOV считается по центру бокса, а не по хитбоксу.
    """

    def __init__(self, cfg: AimConfig) -> None:
        self.cfg = cfg
        self._target: Optional[_Target] = None
        self._smooth_x = 0.0
        self._smooth_y = 0.0
        self._tgt_sx = 0.0
        self._tgt_sy = 0.0
        self._has_smooth = False
        self._confirm = 0

    def reset(self) -> None:
        self._target = None
        self._smooth_x = 0.0
        self._smooth_y = 0.0
        self._tgt_sx = 0.0
        self._tgt_sy = 0.0
        self._has_smooth = False
        self._confirm = 0

    # ---------- helpers ----------

    def _aim_point(self, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        h = y2 - y1
        tx = (x1 + x2) * 0.5
        if self.cfg.aim_zone == "head":
            ty = y1 + h * 0.16
        elif self.cfg.aim_zone == "full":
            ty = (y1 + y2) * 0.5
        else:  # "torso"
            ty = y1 + h * 0.35
        return tx, ty

    def _score(
        self,
        det: Detection,
        enemy_class: int,
        cx: float,
        cy: float,
    ) -> Optional[Tuple[float, float, float, float, float]]:
        cls_id, conf, x1, y1, x2, y2 = det
        if enemy_class != -1 and cls_id != enemy_class:
            return None

        # FOV по центру бокса (а не по точке хитбокса)
        bcx = (x1 + x2) * 0.5
        bcy = (y1 + y2) * 0.5
        if math.hypot(bcx - cx, bcy - cy) > self.cfg.fov_radius:
            return None

        tx, ty = self._aim_point(x1, y1, x2, y2)
        dist = math.hypot(tx - cx, ty - cy)

        # Штраф за низкую уверенность (не тащимся к «мусорной» детекции)
        score = dist * (1.0 + (1.0 - float(conf)) * 0.3)
        return score, tx, ty, x2 - x1, y2 - y1

    def pick(
        self,
        detections: List[Detection],
        enemy_class: int,
        cx: float,
        cy: float,
    ) -> Optional[_Target]:
        candidates: List[Tuple[float, float, float, float, float]] = []
        for det in detections:
            res = self._score(det, enemy_class, cx, cy)
            if res is not None:
                candidates.append(res)

        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0])

        # Гистерезис: если текущая цель всё ещё в списке и не хуже лучшей на hyst% — держим её
        if self._target is not None:
            best_score = candidates[0][0]
            hyst = getattr(self.cfg, "hysteresis_ratio", 1.25)
            for score, tx, ty, w, h in candidates:
                if math.hypot(tx - self._target.tx, ty - self._target.ty) < 25.0:
                    if score <= best_score * hyst:
                        return _Target(tx, ty, w, h)
                    break

        _, tx, ty, w, h = candidates[0]
        return _Target(tx, ty, w, h)

    # ---------- основной шаг ----------

    def compute_step(
        self,
        detections: List[Detection],
        crop_size: int,
        enemy_class: int,
        dt: float = 1.0 / 60.0,
    ) -> Optional[Tuple[float, float]]:
        if not self.cfg.enabled:
            return None

        cx = cy = crop_size * 0.5
        picked = self.pick(detections, enemy_class, cx, cy)

        if picked is None:
            return self._decay()

        # Подтверждение цели
        confirm_needed = int(getattr(self.cfg, "confirm_frames", 2))
        if confirm_needed > 1:
            self._confirm += 1
            if self._confirm < confirm_needed:
                return (0.0, 0.0)

        # EMA-скорость + экстраполяция на полкдра вперёд
        tx, ty = picked.tx, picked.ty
        if self._target is not None:
            dt_safe = max(dt, 1e-3)
            nvx = (tx - self._target.tx) / dt_safe
            nvy = (ty - self._target.ty) / dt_safe
            a = 0.35
            picked.vx = self._target.vx * (1.0 - a) + nvx * a
            picked.vy = self._target.vy * (1.0 - a) + nvy * a
            tx += picked.vx * dt * 0.5
            ty += picked.vy * dt * 0.5

        self._target = picked

        # EMA на целевую точку — сглаживает дрожание хитбокса
        if not self._has_smooth:
            self._tgt_sx, self._tgt_sy = tx, ty
            self._has_smooth = True
        else:
            self._tgt_sx = self._tgt_sx * 0.7 + tx * 0.3
            self._tgt_sy = self._tgt_sy * 0.7 + ty * 0.3

        dx = self._tgt_sx - cx
        dy = self._tgt_sy - cy

        # Мёртвая зона по каждой оси
        dz = float(getattr(self.cfg, "deadzone_px", 1.5))
        if abs(dx) < dz:
            dx = 0.0
        if abs(dy) < dz:
            dy = 0.0

        # Ограничение максимального шага
        max_step = max(
            self.cfg.fov_radius * float(getattr(self.cfg, "max_step_ratio", 0.15)),
            8.0,
        )
        raw = math.hypot(dx, dy)
        if raw > max_step:
            k = max_step / raw
            dx *= k
            dy *= k

        # EMA на выходе
        s = self.cfg.smooth
        self._smooth_x = self._smooth_x * (1.0 - s) + dx * s
        self._smooth_y = self._smooth_y * (1.0 - s) + dy * s

        move_x = self._smooth_x * self.cfg.speed_scale
        move_y = self._smooth_y * self.cfg.speed_scale

        if math.hypot(move_x, move_y) < 1.0:
            return (0.0, 0.0)
        return (move_x, move_y)

    def _decay(self) -> Tuple[float, float]:
        self._target = None
        self._confirm = 0
        self._smooth_x *= 0.7
        self._smooth_y *= 0.7
        if math.hypot(self._smooth_x, self._smooth_y) < 0.5:
            self._smooth_x = 0.0
            self._smooth_y = 0.0
            self._has_smooth = False
            return (0.0, 0.0)
        return (self._smooth_x, self._smooth_y)


# ---------- Backward-compatible wrappers (deprecated) ----------

def pick_best_target(
    detections: List[Detection],
    crop_size: int,
    enemy_class: int,
    cfg: AimConfig,
) -> Optional[Tuple[float, float]]:
    """Deprecated. Используйте AimController.compute_step."""
    ctrl = AimController(cfg)
    cx = cy = crop_size / 2.0
    picked = ctrl.pick(detections, enemy_class, cx, cy)
    if picked is None:
        return None
    return (picked.tx - cx, picked.ty - cy)


def compute_aim_step(
    detections: List[Detection],
    crop_size: int,
    enemy_class: int,
    cfg: AimConfig,
    dt: float = 1.0 / 60.0,
) -> Optional[Tuple[float, float]]:
    """Deprecated. Используйте AimController.compute_step."""
    ctrl = AimController(cfg)
    return ctrl.compute_step(detections, crop_size, enemy_class, dt=dt)
