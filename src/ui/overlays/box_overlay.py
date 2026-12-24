import tkinter as tk
from typing import List

from src.domain.models import Detection
from src.ui.win32_helpers import make_clickthrough


class BoxOverlay:
    """Прозрачный оверлей точно по зоне захвата экрана для отрисовки Bounding Box ИИ."""

    TRANSPARENT_KEY = "#010101"

    def __init__(self, root: tk.Tk, region: tuple[int, int, int, int]):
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

        make_clickthrough(self.win)
        self.win.withdraw()

    def sync(self, enabled: bool, detections: List[Detection], enemy_class: int, model_loaded: bool):
        is_visible = bool(self.win.winfo_viewable())
        if enabled and not is_visible:
            self.win.deiconify()
            make_clickthrough(self.win)
        elif not enabled and is_visible:
            self.win.withdraw()

        if not enabled:
            return

        self.canvas.delete("all")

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
            is_target = (enemy_class == -1) or (cls_id == enemy_class)
            color = "#00b0ff" if cls_id == 0 else "#ff3d3d"
            cls_name = "CT" if cls_id == 0 else "T"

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
