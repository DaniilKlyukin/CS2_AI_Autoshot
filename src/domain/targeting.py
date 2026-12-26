from .models import TargetAssistConfig, Detection


def is_center_on_target(
    detections: list[Detection],
    crop_size: int,
    target_class: int,
    cfg: TargetAssistConfig,
) -> bool:
    cx = cy = crop_size / 2.0
    zone = cfg.focus_zone

    for cls_id, _conf, x1, y1, x2, y2 in detections:
        if target_class != -1 and cls_id != target_class:
            continue

        w = x2 - x1
        h = y2 - y1
        is_large = w >= cfg.min_width_for_shrink

        if zone == "head":
            pad_x = w * max(cfg.hitbox_shrink_x, 0.22) if is_large else w * 0.10
            top_y = y1 + h * 0.02
            bot_y = y1 + h * (0.28 if is_large else 0.35)
        elif zone == "torso":
            pad_x = w * cfg.hitbox_shrink_x if is_large else 0.0
            top_y = y1 + h * 0.03
            bot_y = y1 + h * 0.65
        else:
            pad_x = w * cfg.hitbox_shrink_x if is_large else 0.0
            pad_y = h * cfg.hitbox_shrink_y if is_large else 0.0
            top_y = y1 + pad_y
            bot_y = y2 - pad_y

        if (x1 + pad_x) <= cx <= (x2 - pad_x) and top_y <= cy <= bot_y:
            return True
    return False
