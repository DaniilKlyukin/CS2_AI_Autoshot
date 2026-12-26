import math
from typing import List, Optional, Tuple

from src.domain.models import AimConfig, Detection


def pick_best_target(
    detections: List[Detection],
    crop_size: int,
    enemy_class: int,
    cfg: AimConfig,
) -> Optional[Tuple[float, float]]:
    cx = cy = crop_size / 2.0
    best = None
    best_dist = None
    for cls_id, _conf, x1, y1, x2, y2 in detections:
        if enemy_class != -1 and cls_id != enemy_class:
            continue
        tx = (x1 + x2) / 2.0
        h = y2 - y1
        if cfg.aim_zone == "head":
            ty = y1 + h * 0.16
        else:
            ty = y1 + h * 0.35
        dx = tx - cx
        dy = ty - cy
        dist = math.hypot(dx, dy)
        if dist > cfg.fov_radius:
            continue
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = (dx, dy)
    return best


def compute_aim_step(
    detections: List[Detection],
    crop_size: int,
    enemy_class: int,
    cfg: AimConfig,
) -> Optional[Tuple[float, float]]:
    if not cfg.enabled:
        return None
    best = pick_best_target(detections, crop_size, enemy_class, cfg)
    if best is None:
        return None
    dx, dy = best
    move_x = dx * cfg.speed_scale * cfg.smooth
    move_y = dy * cfg.speed_scale * cfg.smooth
    if math.hypot(move_x, move_y) < 2.0:
        return (0.0, 0.0)
    return (move_x, move_y)