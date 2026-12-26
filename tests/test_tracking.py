import pytest

from src.domain.tracking import BoxTracker, Track, _iou_track_det


def det(cls_id=0, conf=0.9, x1=100, y1=100, x2=140, y2=180):
    return (cls_id, conf, x1, y1, x2, y2)


def test_first_update_returns_empty():
    tr = BoxTracker(min_hits=2)
    assert tr.update([det()]) == []


def test_min_hits_confirmation():
    tr = BoxTracker(min_hits=2)
    d = det()
    assert tr.update([d]) == []
    out = tr.update([d])
    assert len(out) == 1
    assert out[0].hits >= 2


def test_same_track_id_persists():
    tr = BoxTracker(min_hits=2)
    d = det()
    tr.update([d])
    tid = tr.update([d])[0].track_id
    assert tr.update([d])[0].track_id == tid


def test_class_mismatch_no_association():
    tr = BoxTracker(min_hits=2)
    d0 = det(cls_id=0)
    d1 = det(cls_id=1)
    tr.update([d0])
    tr.update([d0])
    out = tr.update([d1])
    assert len(out) == 1
    assert out[0].cls_id == 0
    assert len(tr._tracks) == 2


def test_iou_association_slightly_shifted():
    tr = BoxTracker(min_hits=1, iou_threshold=0.3)
    tr.update([det(x1=100, y1=100, x2=200, y2=200)])
    out = tr.update([det(x1=110, y1=110, x2=210, y2=210)])
    assert len(out) == 1 and out[0].hits == 2


def test_keep_threshold_filters_low_conf():
    tr = BoxTracker(min_hits=1, keep_threshold=0.35, create_threshold=0.5)
    assert tr.update([det(conf=0.2)]) == []
    assert len(tr._tracks) == 0


def test_create_threshold_blocks_new_track():
    tr = BoxTracker(min_hits=1, keep_threshold=0.35, create_threshold=0.5)
    assert tr.update([det(conf=0.4)]) == []
    assert len(tr._tracks) == 0


def test_max_step_rejects_teleport_with_high_iou():
    tr = BoxTracker(min_hits=1, max_step_px=50.0, iou_threshold=0.3)
    tr.update([det(x1=100, y1=100, x2=300, y2=300)])
    tr.update([det(x1=160, y1=100, x2=360, y2=300)])
    t = tr._tracks[0]
    assert t.x1 == pytest.approx(100.0)
    assert t.x2 == pytest.approx(300.0)
    assert t.hits == 2
    assert t.lost == 0


def test_teleport_does_not_kill_track_documents_bug():
    tr = BoxTracker(min_hits=1, max_step_px=50.0, iou_threshold=0.3, max_age=3)
    tr.update([det(x1=100, y1=100, x2=300, y2=300)])
    for _ in range(5):
        tr.update([det(x1=160, y1=100, x2=360, y2=300)])
    t = tr._tracks[0]
    assert t.lost == 0
    assert t.hits == 6
    assert t.x1 == pytest.approx(100.0)


def test_lost_track_extrapolates():
    tr = BoxTracker(min_hits=1, max_age=6)
    tr.update([det(x1=100, y1=100, x2=140, y2=180)])
    tr.update([det(x1=110, y1=100, x2=150, y2=180)])
    t = tr._tracks[0]
    vx, x1_before = t.vx, t.x1
    assert vx > 0
    tr.update([])
    assert t.x1 == pytest.approx(x1_before + vx)


def test_max_age_removes_track():
    tr = BoxTracker(min_hits=1, max_age=3)
    d = det()
    tr.update([d])
    tr.update([d])
    for _ in range(4):
        tr.update([])
    assert len(tr._tracks) == 0


def test_new_track_lost_starts_at_one_documents_bug():
    tr = BoxTracker(min_hits=1)
    tr.update([det()])
    assert len(tr._tracks) == 1
    assert tr._tracks[0].lost == 1
    assert tr._tracks[0].hits == 1


def test_reset():
    tr = BoxTracker(min_hits=1)
    tr.update([det()])
    tr.update([det()])
    assert len(tr._tracks) > 0
    tr.reset()
    assert tr._tracks == []
    assert tr._next_id == 1


def test_velocity_ema_converges():
    tr = BoxTracker(min_hits=1, alpha_vel=0.4)
    for i in range(30):
        tr.update([det(x1=100 + i * 10, y1=100, x2=140 + i * 10, y2=180)])
    assert tr._tracks[0].vx == pytest.approx(10.0, rel=0.1)


def test_iou_helper():
    t = Track(track_id=1, cls_id=0, x1=100, y1=100, x2=200, y2=200, conf=0.9)
    assert _iou_track_det(t, (0, 0.9, 100, 100, 200, 200)) == pytest.approx(1.0)
    assert _iou_track_det(t, (0, 0.9, 300, 300, 400, 400)) == pytest.approx(0.0)
    assert _iou_track_det(t, (0, 0.9, 150, 100, 250, 200)) == pytest.approx(1 / 3, rel=1e-3)