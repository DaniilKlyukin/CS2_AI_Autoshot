import pytest

from src.domain.tracking import BoxTracker
from src.domain.models import Detection


def _det(cls, conf, x1, y1, x2, y2) -> Detection:
    return (cls, conf, x1, y1, x2, y2)


def test_static_box_stabilizes():
    tr = BoxTracker(min_hits=2)
    # шум ±3px по каждой стороне
    noise = [(-2, 1, 2, -1), (3, -2, -3, 2), (0, 3, 1, -3),
             (-3, 0, -1, 1), (2, -1, 3, 2), (-1, 2, -2, -2)]
    for i in range(6):
        dx, dy, dx2, dy2 = noise[i]
        det = _det(0, 0.9, 100 + dx, 100 + dy, 150 + dx2, 200 + dy2)
        tracks = tr.update([det])
    assert len(tracks) == 1
    t = tracks[0]
    # после 6 кадров EMA-шума центр должен быть в пределах 3px от (125, 150)
    assert abs(t.cx - 125) < 3
    assert abs(t.cy - 150) < 3


def test_track_survives_short_gap():
    tr = BoxTracker(min_hits=2, max_age=6)
    for _ in range(3):
        tr.update([_det(0, 0.9, 100, 100, 150, 200)])
    # пропуск 3 кадров
    for _ in range(3):
        tracks = tr.update([])
    assert len(tracks) == 1
    t = tracks[0]
    # экстраполяция по нулевой скорости — позиция та же
    assert 100 <= t.x1 <= 110


def test_track_dies_after_long_gap():
    tr = BoxTracker(min_hits=2, max_age=3)
    for _ in range(3):
        tr.update([_det(0, 0.9, 100, 100, 150, 200)])
    for _ in range(5):
        tracks = tr.update([])
    assert tracks == []


def test_min_hits_filters_single_detection():
    tr = BoxTracker(min_hits=2)
    tracks = tr.update([_det(0, 0.9, 100, 100, 150, 200)])
    assert tracks == []
    tracks = tr.update([_det(0, 0.9, 100, 100, 150, 200)])
    assert len(tracks) == 1


def test_high_jump_rejected():
    tr = BoxTracker(min_hits=2, max_step_px=20)
    for _ in range(3):
        tr.update([_det(0, 0.9, 100, 100, 150, 200)])
    # резкий скачок на 200px
    tracks = tr.update([_det(0, 0.9, 300, 100, 350, 200)])
    # трек остался на старом месте (детекция отброшена как телепорт)
    assert len(tracks) == 1
    assert tracks[0].cx < 200


def test_new_track_requires_create_threshold():
    tr = BoxTracker(min_hits=2, create_threshold=0.5, keep_threshold=0.35)
    # слабая детекция не создаёт трек
    tr.update([_det(0, 0.40, 100, 100, 150, 200)])
    tr.update([_det(0, 0.40, 100, 100, 150, 200)])
    assert tr.update([_det(0, 0.40, 100, 100, 150, 200)]) == []
