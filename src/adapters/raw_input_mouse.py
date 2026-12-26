import ctypes
import ctypes.wintypes as w
import threading
from typing import Any, Optional, Tuple

from src.domain.mouse_compensation import MouseAccumulator
from src.domain.ports import MouseSnapshot

WM_INPUT = 0x00FF
WM_QUIT = 0x0012
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0x11
MOUSE_MOVE_ABSOLUTE = 0x01
RIDEV_INPUTSINK = 0x00000100
HWND_MESSAGE = w.HWND(-3)

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t

WNDPROC = ctypes.WINFUNCTYPE(LRESULT, w.HWND, w.UINT, WPARAM, LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", w.UINT),
        ("style", w.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", w.HINSTANCE),
        ("hIcon", w.HANDLE),
        ("hCursor", w.HANDLE),
        ("hbrBackground", w.HANDLE),
        ("lpszMenuName", w.LPCWSTR),
        ("lpszClassName", w.LPCWSTR),
        ("hIconSm", w.HANDLE),
    ]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", w.USHORT),
        ("usUsage", w.USHORT),
        ("dwFlags", w.DWORD),
        ("hwndTarget", w.HWND),
    ]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", w.DWORD),
        ("dwSize", w.DWORD),
        ("hDevice", w.HANDLE),
        ("wParam", WPARAM),
    ]


class _RAWMOUSE_BUTTONS(ctypes.Structure):
    _fields_ = [
        ("usButtonFlags", w.USHORT),
        ("usButtonData", w.USHORT),
    ]


class _RAWMOUSE_UNION(ctypes.Union):
    _fields_ = [
        ("ulButtons", w.ULONG),
        ("buttons", _RAWMOUSE_BUTTONS),
    ]


class RAWMOUSE(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("usFlags", w.USHORT),
        ("u", _RAWMOUSE_UNION),
        ("ulRawButtons", w.ULONG),
        ("lLastX", w.LONG),
        ("lLastY", w.LONG),
        ("ulExtraInformation", w.ULONG),
    ]


class RAWINPUT(ctypes.Structure):
    _fields_ = [
        ("header", RAWINPUTHEADER),
        ("mouse", RAWMOUSE),
    ]


user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

kernel32.GetModuleHandleW.argtypes = [w.LPCWSTR]
kernel32.GetModuleHandleW.restype = w.HINSTANCE
kernel32.GetCurrentThreadId.restype = w.DWORD

user32.DefWindowProcW.argtypes = [w.HWND, w.UINT, WPARAM, LPARAM]
user32.DefWindowProcW.restype = LRESULT

user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = w.ATOM

user32.UnregisterClassW.argtypes = [w.LPCWSTR, w.HINSTANCE]
user32.UnregisterClassW.restype = w.BOOL

user32.CreateWindowExW.argtypes = [
    w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID,
]
user32.CreateWindowExW.restype = w.HWND

user32.DestroyWindow.argtypes = [w.HWND]
user32.DestroyWindow.restype = w.BOOL

user32.RegisterRawInputDevices.argtypes = [
    ctypes.POINTER(RAWINPUTDEVICE), w.UINT, w.UINT
]
user32.RegisterRawInputDevices.restype = w.BOOL

user32.GetRawInputData.argtypes = [
    w.HANDLE, w.UINT, w.LPVOID, ctypes.POINTER(w.UINT), w.UINT
]
user32.GetRawInputData.restype = w.UINT

user32.GetMessageW.argtypes = [ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT]
user32.GetMessageW.restype = w.BOOL

user32.PostThreadMessageW.argtypes = [w.DWORD, w.UINT, WPARAM, LPARAM]
user32.PostThreadMessageW.restype = w.BOOL


class RawMouseReader:
    """Фоновый читатель относительных дельт мыши через WM_INPUT.

    Работает даже когда курсор захвачен игрой: Raw Input приходит
    на уровне устройства, а не через позицию курсора. Программные
    инъекции (SendInput) фильтруются по hDevice == 0, поэтому в
    дельту попадает только реальное движение руки.
    """

    def __init__(self, ignore_injected: bool = True) -> None:
        self._acc = MouseAccumulator(ignore_injected=ignore_injected)
        self._thread: Optional[threading.Thread] = None
        self._tid: Optional[int] = None
        self._hwnd: Optional[int] = None
        self._class_name: Optional[str] = None
        self._hinst = None
        self._wndproc_ref: Optional[Any] = None
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._error = None
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=2.0):
            raise RuntimeError("Raw input thread did not start")
        if self._error is not None:
            raise self._error
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        if self._tid is not None:
            user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._started = False

    def snapshot(self) -> MouseSnapshot:
        return self._acc.snapshot()

    def delta_since(self, snapshot: MouseSnapshot) -> Tuple[int, int]:
        return self._acc.delta_since(snapshot)

    def _wnd_proc(self, hwnd, msg, wparam, lparam):
        if msg == WM_INPUT:
            size = w.UINT(0)
            hdr_size = ctypes.sizeof(RAWINPUTHEADER)
            user32.GetRawInputData(
                w.HANDLE(lparam), RID_INPUT, None, ctypes.byref(size), hdr_size
            )
            if size.value > 0:
                buf = (ctypes.c_ubyte * size.value)()
                read = user32.GetRawInputData(
                    w.HANDLE(lparam), RID_INPUT, buf, ctypes.byref(size), hdr_size
                )
                if read != 0xFFFFFFFF:
                    raw = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
                    if raw.header.dwType == RIM_TYPEMOUSE:
                        if (raw.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0:
                            self._acc.add(
                                raw.mouse.lLastX,
                                raw.mouse.lLastY,
                                raw.header.hDevice,
                            )
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        try:
            self._tid = kernel32.GetCurrentThreadId()
            self._hinst = kernel32.GetModuleHandleW(None)
            self._class_name = f"TargetAssistRawMouse_{self._tid}"
            self._wndproc_ref = WNDPROC(self._wnd_proc)

            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = self._hinst
            wc.lpszClassName = self._class_name

            if not user32.RegisterClassExW(ctypes.byref(wc)):
                raise ctypes.WinError()

            self._hwnd = user32.CreateWindowExW(
                0,
                self._class_name,
                "",
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                None,
                self._hinst,
                None,
            )
            if not self._hwnd:
                raise ctypes.WinError()

            rid = RAWINPUTDEVICE(
                usUsagePage=0x01,
                usUsage=0x02,
                dwFlags=RIDEV_INPUTSINK,
                hwndTarget=self._hwnd,
            )
            if not user32.RegisterRawInputDevices(
                ctypes.byref(rid), 1, ctypes.sizeof(RAWINPUTDEVICE)
            ):
                raise ctypes.WinError()
        except BaseException as exc:
            self._error = exc
        finally:
            self._ready.set()

        if self._error is not None:
            return

        try:
            msg = w.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if self._hwnd:
                user32.DestroyWindow(self._hwnd)
            if self._class_name and self._hinst:
                user32.UnregisterClassW(self._class_name, self._hinst)
