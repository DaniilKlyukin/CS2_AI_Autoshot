from src.application.hotkey_binder import HotkeyBinder
from src.domain.models import HotkeysConfig
from tests.conftest import FakeInput


def test_bind_ok():
    inp = FakeInput()
    inp._next_keys = ["f5"]
    status, key, hk = HotkeyBinder(inp).bind_key("toggle_debug", HotkeysConfig())
    assert status == "ok"
    assert key == "f5"
    assert hk.toggle_debug == "f5"


def test_bind_conflict():
    inp = FakeInput()
    inp._next_keys = ["f2"]  # уже занято toggle_autoshot
    original = HotkeysConfig()
    status, key, hk = HotkeyBinder(inp).bind_key("toggle_debug", original)
    assert status == "conflict"
    assert key == "f2"
    assert hk is original  # не изменён


def test_bind_cancelled_on_esc():
    inp = FakeInput()
    inp._next_keys = ["esc"]
    original = HotkeysConfig()
    status, _, hk = HotkeyBinder(inp).bind_key("toggle_debug", original)
    assert status == "cancelled"
    assert hk is original


def test_bind_cancelled_on_empty():
    inp = FakeInput()  # read_next_key вернёт ""
    original = HotkeysConfig()
    status, _, hk = HotkeyBinder(inp).bind_key("toggle_debug", original)
    assert status == "cancelled"
    assert hk is original
