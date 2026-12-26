import sys
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows raw input")


def test_raw_reader_start_stop_and_empty_snapshot():
    from src.adapters.raw_input_mouse import RawMouseReader

    reader = RawMouseReader()
    try:
        try:
            reader.start()
        except Exception as exc:
            pytest.skip(f"Raw input unavailable: {exc}")

        snap = reader.snapshot()
        assert reader.delta_since(snap) == (0, 0)
        time.sleep(0.05)
        assert reader.delta_since(snap) == (0, 0)
    finally:
        reader.stop()
