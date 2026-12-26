import math
import statistics
from collections import deque
from dataclasses import dataclass, replace
from typing import Deque, List, Optional, Tuple

from src.domain.models import Detection, FocusConfig


def shift_detections(
    detections: List[Detection], dx: float, dy: float
) -> List[Detection]:
    """Сдвигает боксы детекций на (dx, dy) в координатах кропа."""
    if dx == 0.0 and dy == 0.0:
        return detections
    return [
        (cls_id, conf, x1 + dx, y1 + dy, x2 + dx, y2 + dy)
        for cls_id, conf, x1, y1, x2, y2 in detections
    ]


def compensate_detections(
    detections: List[Detection],
    mx: float,
    my: float,
    vg: float,
) -> List[Detection]:
    """Компенсирует сдвиг кадра за время инференса реальной дельтой мыши."""
    if mx == 0.0 and my == 0.0:
        return detections
    return shift_detections(detections, -mx * vg, -my * vg)


@dataclass
class _Target:
    tx: float
    ty: float
    w: float
    h: float


class FocusController:
    """Контроллер плавного наведения с компенсацией движения камеры.

    Основные механизмы, убирающие «плавание» боксов и раскачку:

      1. Компенсация собственного сдвига вида с учётом latency_frames:
         из наблюдаемого смещения цели вычитается сдвиг камеры, который
         вызвал наш ранее отправленный шаг мыши.
      2. α-β фильтр в координатах, привязанных к миру (вместо двух EMA):
         сглаживает шум детекции без запаздывания на движущейся цели.
      3. Деление выхода на view_gain: гарантирует, что smooth означает
         реальную долю закрытия ошибки за кадр (без перелёта при vg > 1).
      4. Субпиксельный аккумулятор: отдаёт целые шаги и учитывает в
         компенсации ровно тот шаг, который реально ушёл в мышь.
      5. Независимость коэффициентов от FPS (dt-aware smooth и α-β).
      6. Удержание цели при коротких пропусках детекции (max_lost_frames)
         и повторное подтверждение (confirm_frames) при скачке на другую цель.
      7. Оценка фактического view_gain (свойство `estimated_view_gain`)
         для точной настройки под чувствительность игры.
    """

    def __init__(self, cfg: FocusConfig) -> None:
        self.cfg = cfg
        self._target: Optional[_Target] = None

        # Состояние α-β фильтра (в координатах текущего кадра)
        self._tgt_sx = 0.0
        self._tgt_sy = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._has_smooth = False

        # Состояние подтверждения и потерь
        self._confirm = 0
        self._lost_frames = 0
        self._obs_dt = 0.0

        # Субпиксельный остаток и последний реально отправленный шаг
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._last_out_x = 0.0
        self._last_out_y = 0.0

        # Очередь отправленных шагов для компенсации задержки пайплайна
        self._latency_len = self._desired_queue_len()
        self._move_queue: Deque[Tuple[float, float]] = deque(
            [(0.0, 0.0)] * self._latency_len
        )

        # Диагностика/калибровка view_gain
        self._has_prev_raw = False
        self._prev_raw_tx = 0.0
        self._prev_raw_ty = 0.0
        self._vg_samples: Deque[float] = deque(maxlen=30)

    def _desired_queue_len(self) -> int:
        lat = max(0, int(getattr(self.cfg, "latency_frames", 0)))
        return lat + 1

    def _sync_queue_len(self) -> None:
        want = self._desired_queue_len()
        if want == self._latency_len:
            return
        while len(self._move_queue) < want:
            self._move_queue.appendleft((0.0, 0.0))
        while len(self._move_queue) > want:
            self._move_queue.popleft()
        self._latency_len = want

    def _pop_compensated_move(self) -> Tuple[float, float]:
        self._sync_queue_len()
        return self._move_queue.popleft()

    def _commit_move(self, mx: float, my: float) -> Tuple[float, float]:
        mx = float(mx)
        my = float(my)
        self._move_queue.append((mx, my))
        self._last_out_x = mx
        self._last_out_y = my
        return (mx, my)

    def report_actual_move(self, dx: float, dy: float) -> None:
        """Если внешний код обрезал/изменил возвращённый шаг, передайте фактический."""
        if self._move_queue:
            self._move_queue[-1] = (float(dx), float(dy))
        self._last_out_x = float(dx)
        self._last_out_y = float(dy)

    @property
    def estimated_view_gain(self) -> Optional[float]:
        """Медианная оценка фактического view_gain (px кадра на 1 move unit)."""
        if len(self._vg_samples) < 5:
            return None
        return float(statistics.median(self._vg_samples))

    def effective_view_gain(self) -> float:
        return self._effective_view_gain()

    @property
    def target_velocity(self) -> Tuple[float, float]:
        """Оценка истинной скорости цели в px/s."""
        return (self._vx, self._vy)

    def reset(self) -> None:
        self._target = None
        self._tgt_sx = 0.0
        self._tgt_sy = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._has_smooth = False

        self._confirm = 0
        self._lost_frames = 0
        self._obs_dt = 0.0

        self._rem_x = 0.0
        self._rem_y = 0.0
        self._last_out_x = 0.0
        self._last_out_y = 0.0

        self._latency_len = self._desired_queue_len()
        self._move_queue = deque([(0.0, 0.0)] * self._latency_len)

        self._has_prev_raw = False
        self._prev_raw_tx = 0.0
        self._prev_raw_ty = 0.0
        self._vg_samples.clear()

    def _effective_view_gain(self) -> float:
        cfg_vg = max(float(getattr(self.cfg, "view_gain", 1.0)), 0.05)
        if getattr(self.cfg, "auto_calibrate_gain", False) and len(self._vg_samples) >= 8:
            est = float(statistics.median(self._vg_samples))
            return max(0.1, min(est, 5.0))
        return cfg_vg

    def _update_gain_estimate(
        self, tx: float, ty: float, comp_mx: float, comp_my: float
    ) -> None:
        if not self._has_prev_raw:
            return
        move_sq = comp_mx * comp_mx + comp_my * comp_my
        if move_sq < 9.0:  # меньше 3 единиц — слишком много шума
            return

        obs_dx = tx - self._prev_raw_tx
        obs_dy = ty - self._prev_raw_ty

        # Проекция наблюдаемого сдвига на направление -comp_move
        par = -(obs_dx * comp_mx + obs_dy * comp_my) / math.sqrt(move_sq)
        perp = abs(obs_dx * (-comp_my) + obs_dy * comp_mx) / math.sqrt(move_sq)

        # Отбрасываем кадры, где цель явно активно стрейфила поперёк
        if perp > max(6.0, 0.6 * abs(par)):
            return

        k = -(obs_dx * comp_mx + obs_dy * comp_my) / move_sq
        if 0.05 <= k <= 10.0:
            self._vg_samples.append(k)

    def _aim_point(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> Tuple[float, float]:
        h = y2 - y1
        tx = (x1 + x2) * 0.5
        if self.cfg.focus_zone == "head":
            ty = y1 + h * 0.16
        elif self.cfg.focus_zone == "full":
            ty = (y1 + y2) * 0.5
        else:
            ty = y1 + h * 0.35
        return tx, ty

    # обратная совместимость
    _focus_point = _aim_point

    def _score(
        self, det: Detection, target_class: int, cx: float, cy: float
    ):
        cls_id, conf, x1, y1, x2, y2 = det
        if target_class != -1 and cls_id != target_class:
            return None
        bcx = (x1 + x2) * 0.5
        bcy = (y1 + y2) * 0.5
        if math.hypot(bcx - cx, bcy - cy) > self.cfg.scan_radius:
            return None
        tx, ty = self._aim_point(x1, y1, x2, y2)
        dist = math.hypot(tx - cx, ty - cy)
        score = dist * (1.0 + (1.0 - float(conf)) * 0.3)
        return score, tx, ty, x2 - x1, y2 - y1

    def pick(
        self,
        detections: List[Detection],
        target_class: int,
        cx: float,
        cy: float,
        comp_mx: Optional[float] = None,
        comp_my: Optional[float] = None,
        dt: float = 1.0 / 60.0,
    ) -> Optional[_Target]:
        candidates = []
        for det in detections:
            res = self._score(det, target_class, cx, cy)
            if res is not None:
                candidates.append(res)
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0])

        if self._target is not None:
            best_score = candidates[0][0]
            hyst = float(getattr(self.cfg, "hysteresis_ratio", 1.25))
            vg = self._effective_view_gain()

            if comp_mx is None or comp_my is None:
                comp_mx, comp_my = (
                    self._move_queue[0] if self._move_queue else (0.0, 0.0)
                )

            # Ожидаемое положение прошлой цели в текущих координатах кадра
            dt_safe = max(1e-3, min(float(dt), 0.1))
            pred_tx = self._target.tx - comp_mx * vg + self._vx * dt_safe
            pred_ty = self._target.ty - comp_my * vg + self._vy * dt_safe
            match_radius = max(25.0, min(self._target.w, self._target.h) * 0.6)

            for score, tx, ty, w, h in candidates:
                if math.hypot(tx - pred_tx, ty - pred_ty) < match_radius:
                    if score <= best_score * hyst:
                        return _Target(tx, ty, w, h)
                    break

        _, tx, ty, w, h = candidates[0]
        return _Target(tx, ty, w, h)

    select = pick

    def _init_target_state(self, picked: _Target) -> None:
        self._target = picked
        self._tgt_sx = picked.tx
        self._tgt_sy = picked.ty
        self._vx = 0.0
        self._vy = 0.0
        self._has_smooth = True
        self._lost_frames = 0
        self._obs_dt = 0.0
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._prev_raw_tx = picked.tx
        self._prev_raw_ty = picked.ty
        self._has_prev_raw = True

    def compute_step(
        self,
        detections: List[Detection],
        crop_size: int,
        target_class: int,
        dt: float = 1.0 / 60.0,
        manual_mx: float = 0.0,
        manual_my: float = 0.0,
    ) -> Optional[Tuple[float, float]]:
        if not self.cfg.enabled:
            self.reset()
            return None

        dt_safe = max(1e-3, min(float(dt), 0.1))
        cx = cy = crop_size * 0.5
        vg = self._effective_view_gain()

        # Извлекаем именно тот шаг, который к текущему кадру реально сдвинул картинку
        comp_mx, comp_my = self._pop_compensated_move()
        comp_mx += float(manual_mx)
        comp_my += float(manual_my)

        picked = self.pick(
            detections,
            target_class,
            cx,
            cy,
            comp_mx=comp_mx,
            comp_my=comp_my,
            dt=dt_safe,
        )

        if picked is None:
            return self._handle_lost(comp_mx, comp_my, vg, dt_safe)

        settle = max(1, int(getattr(self.cfg, "confirm_frames", 2)))
        tx, ty = picked.tx, picked.ty

        # --- Первый захват цели ---
        if self._target is None or not self._has_smooth:
            self._init_target_state(picked)
            self._confirm = 1
            if settle > 1:
                return self._commit_move(0.0, 0.0)
        else:
            # --- Проверка на скачок / смену цели ---
            old_tx = self._target.tx - comp_mx * vg
            old_ty = self._target.ty - comp_my * vg
            true_dx = tx - old_tx
            true_dy = ty - old_ty
            jump = math.hypot(true_dx, true_dy)
            jump_thr = max(100.0, max(self._target.w, self._target.h) * 1.5)

            if jump > jump_thr:
                # Переключились на другую цель — заново подтверждаем и сбрасываем скорость
                self._init_target_state(picked)
                self._confirm = 1
                if settle > 1:
                    return self._commit_move(0.0, 0.0)
            else:
                # --- Подтверждённое сопровождение той же цели ---
                self._update_gain_estimate(tx, ty, comp_mx, comp_my)
                self._prev_raw_tx = tx
                self._prev_raw_ty = ty
                self._has_prev_raw = True

                vg = self._effective_view_gain()
                obs_dt = self._obs_dt + dt_safe
                self._obs_dt = 0.0
                self._lost_frames = 0
                self._target = picked

                # α-β фильтр с компенсацией сдвига вида (нулевое отставание при v=const)
                pred_x = self._tgt_sx - comp_mx * vg + self._vx * dt_safe
                pred_y = self._tgt_sy - comp_my * vg + self._vy * dt_safe

                res_x = tx - pred_x
                res_y = ty - pred_y

                base_alpha = max(
                    0.05, min(float(getattr(self.cfg, "filter_alpha", 0.45)), 0.95)
                )
                alpha = 1.0 - (1.0 - base_alpha) ** (dt_safe * 60.0)
                alpha = max(0.05, min(alpha, 0.95))
                beta = (alpha * alpha) / (2.0 - alpha)

                self._tgt_sx = pred_x + alpha * res_x
                self._tgt_sy = pred_y + alpha * res_y
                self._vx += (beta / obs_dt) * res_x
                self._vy += (beta / obs_dt) * res_y

                self._confirm += 1
                if self._confirm < settle:
                    return self._commit_move(0.0, 0.0)

        # --- Расчёт ошибки до цели ---
        dx = self._tgt_sx - cx
        dy = self._tgt_sy - cy

        # Компенсация задержки пайплайна на движущейся цели (с безопасным ограничением)
        lat_frames = max(0, int(getattr(self.cfg, "latency_frames", 0)))
        if lat_frames > 0 and self._target is not None:
            lat_sec = lat_frames * dt_safe
            lead_x = self._vx * lat_sec
            lead_y = self._vy * lat_sec
            max_lead_x = max(12.0, self._target.w * 0.5)
            max_lead_y = max(12.0, self._target.h * 0.5)
            dx += max(-max_lead_x, min(lead_x, max_lead_x))
            dy += max(-max_lead_y, min(lead_y, max_lead_y))

        # Радиальная мёртвая зона
        dz = float(getattr(self.cfg, "deadzone_px", 1.5))
        if math.hypot(dx, dy) < dz:
            self._rem_x = 0.0
            self._rem_y = 0.0
            return self._commit_move(0.0, 0.0)

        # Коэффициент схождения (независим от FPS)
        raw_gain = max(0.0, min(self.cfg.smooth * self.cfg.speed_scale, 1.0))
        if raw_gain <= 0.0:
            self._rem_x = 0.0
            self._rem_y = 0.0
            return self._commit_move(0.0, 0.0)
        if raw_gain >= 0.9999:
            eff_gain = 1.0
        else:
            eff_gain = 1.0 - (1.0 - raw_gain) ** (dt_safe * 60.0)

        # Желаемый сдвиг картинки в crop-пикселях + ограничение максимального шага
        step_px_x = dx * eff_gain
        step_px_y = dy * eff_gain

        max_step_px = max(
            self.cfg.scan_radius * float(getattr(self.cfg, "max_step_ratio", 0.15)),
            8.0,
        )
        step_len = math.hypot(step_px_x, step_px_y)
        if step_len > max_step_px:
            k = max_step_px / step_len
            step_px_x *= k
            step_px_y *= k

        # Перевод crop-пикселей в единицы move_relative (убирает перелёт при view_gain != 1)
        move_x = step_px_x / vg
        move_y = step_px_y / vg

        # Субпиксельный аккумулятор для целочисленного ввода мыши
        if getattr(self.cfg, "integer_steps", True):
            self._rem_x += move_x
            self._rem_y += move_y
            out_x = float(round(self._rem_x))
            out_y = float(round(self._rem_y))
            self._rem_x -= out_x
            self._rem_y -= out_y
        else:
            out_x, out_y = move_x, move_y

        return self._commit_move(out_x, out_y)

    def _handle_lost(
        self, comp_mx: float, comp_my: float, vg: float, dt_safe: float
    ) -> Tuple[float, float]:
        self._has_prev_raw = False
        max_lost = max(0, int(getattr(self.cfg, "max_lost_frames", 2)))

        if self._target is not None and self._lost_frames < max_lost:
            # Короткое моргание детекции: сохраняем цель и двигаем её прогноз
            self._lost_frames += 1
            self._obs_dt += dt_safe
            self._tgt_sx = self._tgt_sx - comp_mx * vg + self._vx * dt_safe
            self._tgt_sy = self._tgt_sy - comp_my * vg + self._vy * dt_safe
            self._target.tx = self._target.tx - comp_mx * vg + self._vx * dt_safe
            self._target.ty = self._target.ty - comp_my * vg + self._vy * dt_safe
            self._vx *= 0.85
            self._vy *= 0.85
            return self._decay_output()

        # Цель действительно потеряна — сбрасываем состояние и плавно гасим шаг
        self._target = None
        self._has_smooth = False
        self._vx = 0.0
        self._vy = 0.0
        self._confirm = 0
        self._lost_frames = 0
        self._obs_dt = 0.0
        self._rem_x = 0.0
        self._rem_y = 0.0
        return self._decay_output()

    def _decay_output(self) -> Tuple[float, float]:
        # Затухаем именно последний отправленный шаг (без деления на speed_scale)
        dx = self._last_out_x * 0.7
        dy = self._last_out_y * 0.7
        if math.hypot(dx, dy) < 0.5:
            return self._commit_move(0.0, 0.0)
        if getattr(self.cfg, "integer_steps", True):
            dx = float(round(dx))
            dy = float(round(dy))
        return self._commit_move(dx, dy)

    # обратная совместимость
    def _decay(self) -> Tuple[float, float]:
        return self._handle_lost(0.0, 0.0, self._effective_view_gain(), 1.0 / 60.0)


def select_target(
    detections: List[Detection],
    crop_size: int,
    target_class: int,
    cfg: FocusConfig,
) -> Optional[Tuple[float, float]]:
    """Разовая обёртка: возвращает смещение (dx, dy) от центра кадра или None."""
    ctrl = FocusController(cfg)
    cx = cy = crop_size * 0.5
    picked = ctrl.pick(detections, target_class, cx, cy)
    if picked is None:
        return None
    return (picked.tx - cx, picked.ty - cy)


def compute_focus_step(
    detections: List[Detection],
    crop_size: int,
    target_class: int,
    cfg: FocusConfig,
    dt: float = 1.0 / 60.0,
) -> Optional[Tuple[float, float]]:
    """Разовая обёртка без сохранения истории (confirm_frames принудительно = 1).

    Для полноценной компенсации сдвига камеры храните экземпляр
    FocusController между кадрами и вызывайте ctrl.compute_step(...).
    """
    ctrl = FocusController(replace(cfg, confirm_frames=1))
    return ctrl.compute_step(detections, crop_size, target_class, dt=dt)
