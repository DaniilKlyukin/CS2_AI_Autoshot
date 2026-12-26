import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.domain.models import Detection, FocusConfig


@dataclass
class _Target:
    tx: float
    ty: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0


class FocusController:
    """Контроллер плавного наведения центра экрана на цель.

    Обеспечивает:
      * гистерезис выбора цели (без переключений между близкими объектами);
      * подтверждение цели перед движением (settle_frames);
      * EMA-скорость + экстраполяцию для компенсации задержки детекции;
      * ограничение шага (max_step_ratio);
      * мёртвую зону (deadzone_px);
      * EMA на целевую точку;
      * плавное затухание при потере цели.
    """

    def __init__(self, cfg: FocusConfig) -> None:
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

    def _focus_point(self, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        h = y2 - y1
        tx = (x1 + x2) * 0.5
        if self.cfg.focus_zone == "head":
            ty = y1 + h * 0.16
        elif self.cfg.focus_zone == "full":
            ty = (y1 + y2) * 0.5
        else:
            ty = y1 + h * 0.35
        return tx, ty

    def _score(
        self,
        det: Detection,
        target_class: int,
        cx: float,
        cy: float,
    ) -> Optional[Tuple[float, float, float, float, float]]:
        cls_id, conf, x1, y1, x2, y2 = det
        if target_class != -1 and cls_id != target_class:
            return None

        bcx = (x1 + x2) * 0.5
        bcy = (y1 + y2) * 0.5
        if math.hypot(bcx - cx, bcy - cy) > self.cfg.scan_radius:
            return None

        tx, ty = self._focus_point(x1, y1, x2, y2)
        dist = math.hypot(tx - cx, ty - cy)
        score = dist * (1.0 + (1.0 - float(conf)) * 0.3)
        return score, tx, ty, x2 - x1, y2 - y1

    def select(
        self,
        detections: List[Detection],
        target_class: int,
        cx: float,
        cy: float,
    ) -> Optional[_Target]:
        candidates: List[Tuple[float, float, float, float, float]] = []
        for det in detections:
            res = self._score(det, target_class, cx, cy)
            if res is not None:
                candidates.append(res)
        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0])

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

    def compute_step(
        self,
        detections: List[Detection],
        crop_size: int,
        target_class: int,
        dt: float = 1.0 / 60.0,
    ) -> Optional[Tuple[float, float]]:
        if not self.cfg.enabled:
            return None

        cx = cy = crop_size * 0.5
        picked = self.select(detections, target_class, cx, cy)
        if picked is None:
            return self._decay()

        settle = int(getattr(self.cfg, "settle_frames", 2))
        if settle > 1:
            self._confirm += 1
            if self._confirm < settle:
                return (0.0, 0.0)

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

        if not self._has_smooth:
            self._tgt_sx, self._tgt_sy = tx, ty
            self._has_smooth = True
        else:
            self._tgt_sx = self._tgt_sx * 0.7 + tx * 0.3
            self._tgt_sy = self._tgt_sy * 0.7 + ty * 0.3

        dx = self._tgt_sx - cx
        dy = self._tgt_sy - cy

        dz = float(getattr(self.cfg, "deadzone_px", 1.5))
        if abs(dx) < dz:
            dx = 0.0
        if abs(dy) < dz:
            dy = 0.0

        max_step = max(
            self.cfg.scan_radius * float(getattr(self.cfg, "max_step_ratio", 0.15)),
            8.0,
        )
        raw = math.hypot(dx, dy)
        if raw > max_step:
            k = max_step / raw
            dx *= k
            dy *= k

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
