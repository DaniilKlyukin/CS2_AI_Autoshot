import ctypes
from typing import Optional

import keyboard
import mouse

from src.domain.models import EngineStatus
from src.domain.ports import InputPort


class WinInputAdapter(InputPort):
    def __init__(self):
        self._is_binding_hotkey = False

    def is_pressed(self, key: str) -> bool:
        if not key or self._is_binding_hotkey:
            return False
        try:
            return keyboard.is_pressed(key)
        except Exception:
            return False

    def is_lmb_down(self) -> bool:
        try:
            return ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000
        except Exception:
            return False

    def click_left(self) -> None:
        mouse.click("left")

    def read_next_key(self) -> str:
        while True:
            ev = keyboard.read_event(suppress=False)
            if ev.event_type == keyboard.KEY_DOWN:
                return (ev.name or "").lower()

    @property
    def is_binding_hotkey(self) -> bool:
        return self._is_binding_hotkey

    @is_binding_hotkey.setter
    def is_binding_hotkey(self, value: bool) -> None:
        self._is_binding_hotkey = value
