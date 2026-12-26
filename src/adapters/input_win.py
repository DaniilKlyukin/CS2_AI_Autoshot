import ctypes

import keyboard
import mouse

from src.domain.ports import InputPort


class WinInputAdapter(InputPort):
    def __init__(self):
        self._is_binding_hotkey = False
        self._rem_x = 0.0
        self._rem_y = 0.0

    # ...

    def move_relative(self, dx, dy):
        self._rem_x += float(dx)
        self._rem_y += float(dy)
        ix = int(self._rem_x)
        iy = int(self._rem_y)
        self._rem_x -= ix
        self._rem_y -= iy
        if ix == 0 and iy == 0:
            return
        INPUT_MOUSE = 0
        MOUSEEVENTF_MOVE = 0x0001
        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long),
                        ("mouseData", ctypes.c_ulong), ("dwFlags", ctypes.c_ulong),
                        ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]
        class INPUT(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]
        inp = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(dx=ix, dy=iy, mouseData=0, dwFlags=MOUSEEVENTF_MOVE, time=0, dwExtraInfo=None))
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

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
