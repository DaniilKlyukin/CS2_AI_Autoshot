import ctypes
import tkinter as tk
from typing import List, Tuple

from src.detector import Detection


def _make_clickthrough(win: tk.Toplevel):
    """Делает окно на Windows полностью проницаемым для кликов мыши."""
    try:
        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
    except Exception:
        pass


class BoxOverlay:
    """Прозрачный оверлей точно по зоне захвата экрана для отрисовки Bounding Box ИИ."""

    TRANSPARENT_KEY = "#010101"

    def __init__(self, root: tk.Tk, region: Tuple[int, int, int, int]):
        x0, y0, x1, y1 = region
        size = x1 - x0
        self.size = size

        self.win = tk.Toplevel(root)
        self.win.title("CS2 AI Boxes")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        try:
            self.win.attributes("-toolwindow", True)
            self.win.attributes("-transparentcolor", self.TRANSPARENT_KEY)
        except tk.TclError:
            pass

        self.win.configure(bg=self.TRANSPARENT_KEY)
        self.win.geometry(f"{size}x{size}+{x0}+{y0}")

        self.canvas = tk.Canvas(
            self.win,
            width=size,
            height=size,
            bg=self.TRANSPARENT_KEY,
            highlightthickness=0,
        )
        self.canvas.pack()

        _make_clickthrough(self.win)
        self.win.withdraw()

    def sync(self, enabled: bool, detections: List[Detection], enemy_class: int, model_loaded: bool):
        is_visible = bool(self.win.winfo_viewable())
        if enabled and not is_visible:
            self.win.deiconify()
            _make_clickthrough(self.win)
        elif not enabled and is_visible:
            self.win.withdraw()

        if not enabled:
            return

        self.canvas.delete("all")

        # Лёгкие уголки, показывающие границы зоны зрения ИИ (640x640)
        s = self.size - 1
        c_len = 16
        border_col = "#2b4257"
        for (px, py, dx, dy) in [(1, 1, 1, 1), (s, 1, -1, 1), (1, s, 1, -1), (s, s, -1, -1)]:
            self.canvas.create_line(px, py, px + c_len * dx, py, fill=border_col, width=1)
            self.canvas.create_line(px, py, px, py + c_len * dy, fill=border_col, width=1)

        if not model_loaded:
            self.canvas.create_text(
                self.size // 2, 20,
                text="МОДЕЛЬ НЕ ЗАГРУЖЕНА",
                fill="#ffab40",
                font=("Consolas", 10, "bold"),
            )
            return

        for cls_id, conf, x1, y1, x2, y2 in detections:
            is_target = (cls_id == enemy_class)
            color = "#00b0ff" if cls_id == 0 else "#ff3d3d"
            cls_name = "CT" if cls_id == 0 else "T"

            # Цель рисуем сплошной жирной рамкой, союзника — тонкой пунктирной
            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=color,
                width=2 if is_target else 1,
                dash=() if is_target else (4, 3),
            )

            label = f"{cls_name} {conf:.2f}"
            tx = max(4, x1)
            ty = max(12, y1 - 8)
            self.canvas.create_text(tx + 1, ty + 1, text=label, fill="#080808", anchor="w", font=("Consolas", 9, "bold"))
            self.canvas.create_text(tx, ty, text=label, fill=color, anchor="w", font=("Consolas", 9, "bold"))