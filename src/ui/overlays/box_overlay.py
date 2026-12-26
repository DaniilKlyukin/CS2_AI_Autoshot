import tkinter as tk
from typing import Dict, List, Tuple

from src.domain.tracking import Track
from src.ui.win32_helpers import make_clickthrough


class BoxOverlay:
    """Оверлей рамок ИИ поверх игры.

    Ключевое отличие от наивного варианта:
      * объекты Canvas не пересоздаются каждый кадр — используется пул
        прямоугольников, индексированный по track_id (устраняет мерцание);
      * координаты обновляются через canvas.coords() без delete/recreate;
      * цвет квантован (3 градации по conf) — рамка не мигает от шума conf;
      * цвета фиксированы по классу.
    """

    def __init__(self, root: tk.Tk, region: Tuple[int, int, int, int]) -> None:
        # region = (x, y, width, height) — как отдаёт ScreenCapture
        x, y, w, h = region
        self.region = region

        self.top = tk.Toplevel(root)
        self.top.overrideredirect(True)
        self.top.geometry(f"{w}x{h}+{x}+{y}")
        self.top.attributes("-topmost", True)
        self.top.attributes("-transparentcolor", "black")
        self.top.configure(bg="black")
        self.top.withdraw()

        self.canvas = tk.Canvas(
            self.top,
            bg="black",
            highlightthickness=0,
            bd=0,
            width=w,
            height=h,
        )
        self.canvas.pack(fill="both", expand=True)

        try:
            make_clickthrough(self.top)
        except Exception:
            # если win32 не доступен — оверлей всё равно работает, просто не clickthrough
            pass

        self._rects: Dict[int, Tuple[int, int]] = {}  # track_id -> (rect_id, label_id)
        self._visible = False

    # ---------- helpers ----------

    def _color(self, cls_id: int, conf: float) -> str:
        """Цвет по классу, яркость — 3 градации по conf (без мерцания)."""
        base = (0, 255, 102) if cls_id == 0 else (255, 90, 90)
        if conf > 0.75:
            k = 1.00
        elif conf > 0.55:
            k = 0.85
        else:
            k = 0.70
        r, g, b = (int(c * k) for c in base)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _hide_all(self) -> None:
        for rect_id, label_id in self._rects.values():
            self.canvas.delete(rect_id)
            self.canvas.delete(label_id)
        self._rects.clear()

    # ---------- sync ----------

    def sync(
        self,
        show: bool,
        tracks: List[Track],
        target_class: int,
        model_loaded: bool,
    ) -> None:
        if not show or not model_loaded:
            if self._visible:
                self._hide_all()
                self.top.withdraw()
                self._visible = False
            return

        if not self._visible:
            self.top.deiconify()
            self._visible = True

        active_ids = set()

        for t in tracks:
            if target_class != -1 and t.cls_id != target_class:
                continue
            active_ids.add(t.track_id)

            color = self._color(t.cls_id, t.conf)
            label = f"{'CT' if t.cls_id == 0 else 'T'} {t.conf:.2f}"
            label_y = max(12.0, t.y1 - 14.0)

            existing = self._rects.get(t.track_id)
            if existing is None:
                rect_id = self.canvas.create_rectangle(
                    t.x1, t.y1, t.x2, t.y2,
                    outline=color, width=2,
                )
                label_id = self.canvas.create_text(
                    t.x1 + 4, label_y,
                    anchor="w", fill=color, text=label,
                    font=("Consolas", 9),
                )
                self._rects[t.track_id] = (rect_id, label_id)
            else:
                rect_id, label_id = existing
                self.canvas.coords(rect_id, t.x1, t.y1, t.x2, t.y2)
                self.canvas.coords(label_id, t.x1 + 4, label_y)
                self.canvas.itemconfigure(rect_id, outline=color)
                self.canvas.itemconfigure(label_id, text=label, fill=color)

        # Удаляем неактуальные
        stale = set(self._rects) - active_ids
        for tid in stale:
            rect_id, label_id = self._rects.pop(tid)
            self.canvas.delete(rect_id)
            self.canvas.delete(label_id)
