import threading
import time

import numpy as np
import pytest

from src.application.assist_service import AssistService
from src.domain.ports import MouseSnapshot
from tests.conftest import (
    FakeDebugView, FakeDetector, FakeGrabber, FakeImageStore, FakeInput, FakeSound,
)


@pytest.fixture
def service(tmp_path, make_cfg):
    cfg = make_cfg(
        capture={"raw_captures_dir": str(tmp_path / "raw")},
        recorder={"output_dir": str(tmp_path / "rec")},
    )
    grabber = FakeGrabber(crop_size=640)
    detector = FakeDetector(detections=[])
    inp = FakeInput()
    sound = FakeSound()
    debug = FakeDebugView()
    store = FakeImageStore()
    svc = AssistService(
        cfg=cfg,
        grabber=grabber,
        detector_factory=lambda: detector,
        input_port=inp,
        sound_port=sound,
        debug_view=debug,
        image_store=store,
    )
    return svc, cfg, grabber, detector, inp, sound, debug, store


def test_switch_enemy_cycles(service):
    svc, _, _, _, _, sound, _, _ = service
    assert svc.target_class == 0
    svc.switch_enemy()
    assert svc.target_class == 1
    svc.switch_enemy()
    assert svc.target_class == -1
    svc.switch_enemy()
    assert svc.target_class == 0
    assert sound.played == ["t", "on", "ct"]


def test_toggle_assist(service):
    svc, _, _, _, _, sound, _, _ = service
    svc.toggle_assist()
    assert svc.auto_check is True and "on" in sound.played
    svc.toggle_assist()
    assert svc.auto_check is False and "off" in sound.played


def test_toggle_boxes_clears_detections_on_disable(service):
    svc, _, _, _, _, _, _, _ = service
    svc.last_detections = [(0, 0.9, 1, 2, 3, 4)]
    svc.toggle_boxes()
    assert svc.show_boxes is True
    assert svc.last_detections
    svc.toggle_boxes()
    assert svc.show_boxes is False
    assert svc.last_detections == []


def test_get_status_fields(service):
    svc, _, grabber, _, _, _, _, _ = service
    st = svc.get_status()
    assert st.crop_size == 640
    assert st.target_class == 0
    assert st.auto_check is False
    assert st.detections == []
    assert st.tracks == []
    assert st.model_loaded is True


def test_save_smart_sample_writes_yolo_label(service, tmp_path):
    svc, cfg, _, _, _, _, _, store = service
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = [(0, 0.9, 100, 200, 300, 400), (1, 0.8, 320, 320, 420, 420)]
    svc._save_smart_sample(frame, dets, "ct")

    sub = tmp_path / "rec" / "ct_only"
    labels = list((sub / "labels").glob("*.txt"))
    assert len(labels) == 1
    lines = labels[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    p = lines[0].split()
    assert int(p[0]) == 0
    assert float(p[1]) == pytest.approx(0.3125)
    assert float(p[2]) == pytest.approx(0.46875)
    assert float(p[3]) == pytest.approx(0.3125)
    assert float(p[4]) == pytest.approx(0.3125)

    p2 = lines[1].split()
    assert int(p2[0]) == 1
    assert float(p2[1]) == pytest.approx(370 / 640)
    assert float(p2[2]) == pytest.approx(370 / 640)
    assert float(p2[3]) == pytest.approx(100 / 640)
    assert float(p2[4]) == pytest.approx(100 / 640)

    assert svc.recorded_count == 1


def test_reload_detector_missing_weights(tmp_path, make_cfg):
    cfg = make_cfg(
        capture={"raw_captures_dir": str(tmp_path / "raw")},
        recorder={"output_dir": str(tmp_path / "rec")},
    )

    def failing_factory():
        raise FileNotFoundError("no weights")

    svc = AssistService(
        cfg=cfg,
        grabber=FakeGrabber(),
        detector_factory=failing_factory,
        input_port=FakeInput(),
        sound_port=FakeSound(),
        debug_view=FakeDebugView(),
        image_store=FakeImageStore(),
    )
    assert svc._detector is None
    assert "Нет весов" in svc.model_info
    assert svc.get_status().model_loaded is False


def test_toggle_aim(service):
    svc, _, _, _, _, sound, _, _ = service
    svc.toggle_aim()
    assert svc.aim_enabled is True and "on" in sound.played
    svc.toggle_aim()
    assert svc.aim_enabled is False and "off" in sound.played


class FakeMouseTracker:
    def __init__(self):
        self._x = 0
        self._y = 0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def snapshot(self):
        self._x += 10
        self._y += 5
        return MouseSnapshot(self._x, self._y)

    def delta_since(self, snapshot):
        return self._x - snapshot.x, self._y - snapshot.y


def test_loop_does_not_name_error_with_active_trigger(service):
    svc, _, _, detector, inp, _, _, _ = service
    detector._detections = [(0, 0.9, 300, 300, 340, 400)]
    svc._detector = detector
    svc.auto_check = True
    svc._running = True

    errors = []
    orig_hook = threading.excepthook

    def hook(args):
        errors.append(args.exc_value)

    threading.excepthook = hook
    try:
        t = threading.Thread(target=svc._loop, daemon=True)
        t.start()
        assert inp.first_press_event.wait(timeout=2.0), "_loop не стартовал"
        time.sleep(0.05)
        svc._running = False
        t.join(timeout=1.5)
    finally:
        threading.excepthook = orig_hook

    assert not errors, f"_loop упал: {errors!r}"


def test_loop_uses_mouse_delta_compensation(tmp_path, make_cfg):
    cfg = make_cfg(
        capture={"raw_captures_dir": str(tmp_path / "raw")},
        recorder={"output_dir": str(tmp_path / "rec")},
        aim={
            "enabled": True,
            "confirm_frames": 1,
            "scan_radius": 300.0,
            "smooth": 1.0,
            "deadzone_px": 0.0,
        },
    )
    grabber = FakeGrabber(crop_size=640)
    detector = FakeDetector(detections=[(0, 0.9, 300, 300, 340, 400)])
    inp = FakeInput()
    mouse = FakeMouseTracker()
    svc = AssistService(
        cfg=cfg,
        grabber=grabber,
        detector_factory=lambda: detector,
        input_port=inp,
        sound_port=FakeSound(),
        debug_view=FakeDebugView(),
        image_store=FakeImageStore(),
        mouse_tracker=mouse,
    )
    svc.auto_check = True

    errors = []
    orig_hook = threading.excepthook

    def hook(args):
        errors.append(args.exc_value)

    threading.excepthook = hook
    try:
        svc.start()
        time.sleep(0.2)
    finally:
        svc.stop()
        threading.excepthook = orig_hook

    assert mouse.started and mouse.stopped
    assert not errors, f"_loop упал: {errors!r}"
