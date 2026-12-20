from dataclasses import replace
from src.domain.models import HotkeysConfig
from src.domain.ports import InputPort

HOTKEY_FIELDS = (
    "screenshot",
    "toggle_autoshot",
    "switch_enemy",
    "hold_trigger",
    "toggle_debug",
    "toggle_hud",
    "toggle_panel",
    "toggle_record",
    "switch_record_mode",
    "toggle_radar",
)


class HotkeyBinder:
    """Захват новой клавиши через InputPort с проверкой дублей. Без UI и tkinter."""

    def __init__(self, input_port: InputPort):
        self.input_port = input_port

    def bind_key(self, field_name: str, hotkeys: HotkeysConfig):
        """
        Блокирующе ждёт нажатия клавиши.

        Возвращает (status, key_name, hotkeys), где status:
          "ok"      — клавиша назначена, hotkeys обновлён
          "conflict"— клавиша уже занята другим полем
          "cancelled" — нажат ESC или клавиша пустая
        """
        while True:
            key_name = (self.input_port.read_next_key() or "").lower()
            if key_name == "esc" or not key_name:
                return "cancelled", "", hotkeys

            for other in HOTKEY_FIELDS:
                if other != field_name and getattr(hotkeys, other) == key_name:
                    return "conflict", key_name, hotkeys

            return "ok", key_name, replace(hotkeys, **{field_name: key_name})
