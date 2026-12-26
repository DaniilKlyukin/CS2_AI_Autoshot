import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from src.domain.models import Detection


@dataclass
class Track:
    track_id: int
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    age: int = 0
    hits: int = 1
    lost: int = 0
    vx: float = 0.0
    vy: float = 0.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    def as_detection(self) -> Detection:
        return (self.cls_id, self.conf, self.x1, self.y1, self.x2, self.y2)


def _iou_track_det(t: Track, det: Detection) -> float:
    _, _, bx1, by1, bx2, by2 = det
    ix1 = max(t.x1, bx1)
    iy1 = max(t.y1, by1)
    ix2 = min(t.x2, bx2)
    iy2 = min(t.y2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, t.w) * max(0.0, t.h)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


class BoxTracker:
    """IoU-трекер с EMA-сглаживанием координат, персистентностью и экстраполяцией.

    Устраняет дрожание/мерцание боксов между кадрами:
      * EMA на центр и размер отдельно (размер «не дышит»);
      * пропуск детекции до max_age кадров не убивает трек;
      * экстраполяция по EMA-скорости для потерянных треков;
      * двойной порог conf (create/keep) убирает мигание на границе;
      * max_step_px блокирует «телепорт» бокса на ложную детекцию.
    """

    def __init__(
        self,
        iou_threshold: float = 0.35,
        alpha_pos: float = 0.55,
        alpha_size: float = 0.35,
        alpha_conf: float = 0.60,
        alpha_vel: float = 0.40,
        max_age: int = 6,
        min_hits: int = 2,
        max_step_px: float = 80.0,
        create_threshold: float = 0.50,
        keep_threshold: float = 0.35,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.alpha_pos = alpha_pos
        self.alpha_size = alpha_size
        self.alpha_conf = alpha_conf
        self.alpha_vel = alpha_vel
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_step_px = max_step_px
        self.create_threshold = create_threshold
        self.keep_threshold = keep_threshold

        self._tracks: List[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def compensate_camera(self, dx: float, dy: float) -> None:
        if dx == 0.0 and dy == 0.0:
            return
        for t in self._tracks:
            t.x1 += dx
            t.x2 += dx
            t.y1 += dy
            t.y2 += dy

    def update(self, detections: List[Detection]) -> List[Track]:
        dets = [d for d in detections if d[1] >= self.keep_threshold]

        # 1) Ассоциация: для каждой детекции — лучший трек по IoU (жадно по conf)
        used_tracks: Set[int] = set()
        det_order = sorted(range(len(dets)), key=lambda i: dets[i][1], reverse=True)
        matched: List[Tuple[int, int]] = []
        unmatched: Set[int] = set(range(len(dets)))

        for di in det_order:
            det = dets[di]
            best_ti: Optional[int] = None
            best_iou = self.iou_threshold
            for ti, t in enumerate(self._tracks):
                if ti in used_tracks or t.cls_id != det[0]:
                    continue
                v = _iou_track_det(t, det)
                if v > best_iou:
                    best_iou = v
                    best_ti = ti
            if best_ti is not None:
                used_tracks.add(best_ti)
                matched.append((best_ti, di))
                unmatched.discard(di)

        # 2) Обновляем сматченные
        for ti, di in matched:
            self._update_track(self._tracks[ti], dets[di])

        # 3) Новые треки — только для уверенных детекций
        for di in unmatched:
            det = dets[di]
            if det[1] >= self.create_threshold:
                self._tracks.append(self._make_track(det))

        # 4) Старение неподтверждённых + экстраполяция потерянных
        for ti, t in enumerate(self._tracks):
            if ti in used_tracks:
                continue
            t.lost += 1
            if t.hits >= 2 and t.lost <= 2:
                t.x1 += t.vx
                t.y1 += t.vy
                t.x2 += t.vx
                t.y2 += t.vy
            t.vx *= 0.5
            t.vy *= 0.5
            t.age += 1

        # 5) Чистим давно потерянные
        self._tracks = [
            t for t in self._tracks
            if t.lost <= self.max_age
        ]

        # 6) Возвращаем подтверждённые «живые»
        return [
            t for t in self._tracks
            if t.hits >= self.min_hits and t.lost <= self.max_age
        ]

    def _make_track(self, det: Detection) -> Track:
        cls_id, conf, x1, y1, x2, y2 = det
        t = Track(
            track_id=self._next_id,
            cls_id=int(cls_id),
            x1=float(x1),
            y1=float(y1),
            x2=float(x2),
            y2=float(y2),
            conf=float(conf),
        )
        self._next_id += 1
        return t

    def _update_track(self, t: Track, det: Detection) -> None:
        _, conf, x1, y1, x2, y2 = det
        nx1, ny1, nx2, ny2 = float(x1), float(y1), float(x2), float(y2)

        ncx = (nx1 + nx2) * 0.5
        ncy = (ny1 + ny2) * 0.5
        old_cx, old_cy = t.cx, t.cy

        # Защита от перескока на ложную детекцию
        if math.hypot(ncx - old_cx, ncy - old_cy) > self.max_step_px:
            t.lost = 0
            t.hits += 1
            t.age += 1
            return

        nw = nx2 - nx1
        nh = ny2 - ny1
        ow, oh = t.w, t.h

        # EMA отдельно для центра и размера
        cx = old_cx * (1.0 - self.alpha_pos) + ncx * self.alpha_pos
        cy = old_cy * (1.0 - self.alpha_pos) + ncy * self.alpha_pos
        w = ow * (1.0 - self.alpha_size) + nw * self.alpha_size
        h = oh * (1.0 - self.alpha_size) + nh * self.alpha_size

        # EMA-скорость (пикселей / кадр) для экстраполяции
        t.vx = t.vx * (1.0 - self.alpha_vel) + (cx - old_cx) * self.alpha_vel
        t.vy = t.vy * (1.0 - self.alpha_vel) + (cy - old_cy) * self.alpha_vel

        t.x1 = cx - w * 0.5
        t.x2 = cx + w * 0.5
        t.y1 = cy - h * 0.5
        t.y2 = cy + h * 0.5
        t.conf = t.conf * (1.0 - self.alpha_conf) + float(conf) * self.alpha_conf

        t.lost = 0
        t.hits += 1
        t.age += 1
