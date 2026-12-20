import tkinter as tk
from typing import List

from src.domain.radar_dsp import level_to_color


class RadarOverlay:
    TRANSPARENT_KEY = "#010101"

    def __init__(self, root: tk.Tk, radar_cfg):
        self.cfg = radar_cfg
        self.win = tk.Toplevel(root)
        self.win.title("CS2 Sound Radar")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", radar_cfg.opacity)
        try:
            self.win.attributes("-toolwindow", True)
            self.win.attributes("-transparentcolor", self.TRANSPARENT_KEY)
        except tk.TclError:
            pass

        self.win.configure(bg=self.TRANSPARENT_KEY)
        self.win.geometry(f"+{radar_cfg.x}+{radar_cfg.y}")

        self.canvas = tk.Canvas(
            self.win,
            width=radar_cfg.size,
            height=radar_cfg.size,
            bg=self.TRANSPARENT_KEY,
            highlightthickness=0,
        )
        self.canvas.pack()

        self._drag_x = 0
        self._drag_y = 0
        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)

        self._built_size = -1
        self._built_sectors = -1
        self._built_shape = ""
        self.sector_ids: List[int] = []
        self.rebuild_geometry("semicircle" if radar_cfg.shape_mode == "semicircle" else "circle")

        if not radar_cfg.enabled:
            self.win.withdraw()

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.win.winfo_x() + (event.x - self._drag_x)
        y = self.win.winfo_y() + (event.y - self._drag_y)
        self.win.geometry(f"+{x}+{y}")
        self.cfg.x = x
        self.cfg.y = y

    def set_opacity(self, val: float):
        self.win.attributes("-alpha", val)

    def rebuild_geometry(self, shape: str):
        size = int(self.cfg.size)
        n_sec = max(4, int(self.cfg.sectors))
        if size == self._built_size and n_sec == self._built_sectors and shape == self._built_shape:
            return

        self._built_size = size
        self._built_sectors = n_sec
        self._built_shape = shape

        self.canvas.delete("all")
        self.sector_ids.clear()

        pad = 4
        outer_r = (size / 2.0) - pad
        inner_r = outer_r * 0.24
        cx = size / 2.0

        if shape == "semicircle":
            cy = outer_r + pad
            height = int(cy + inner_r + 6)
            self.canvas.config(width=size, height=height)

            self.canvas.create_arc(
                cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
                start=0, extent=180, style=tk.PIESLICE,
                fill="#10131a", outline="#323b4a", width=2,
            )

            step = 180.0 / n_sec
            gap = min(2.0, step * 0.12)
            extent = step - gap

            for i in range(n_sec):
                center_cw = -90.0 + (i + 0.5) * step
                tk_start = 90.0 - (center_cw + extent / 2.0)
                arc_id = self.canvas.create_arc(
                    cx - outer_r + 3, cy - outer_r + 3,
                    cx + outer_r - 3, cy + outer_r - 3,
                    start=tk_start, extent=extent, style=tk.PIESLICE,
                    fill="#181d27", outline="#10131a", width=1,
                )
                self.sector_ids.append(arc_id)

            mid_r = outer_r * 0.62
            self.canvas.create_arc(
                cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
                start=0, extent=180, style=tk.ARC,
                outline="#252c38", width=1, dash=(3, 3),
            )
        else:
            cy = size / 2.0
            self.canvas.config(width=size, height=size)

            self.canvas.create_oval(
                cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
                fill="#10131a", outline="#323b4a", width=2,
            )

            step = 360.0 / n_sec
            gap = min(2.0, step * 0.12)
            extent = step - gap

            for i in range(n_sec):
                center_cw = i * step
                tk_start = 90.0 - (center_cw + extent / 2.0)
                arc_id = self.canvas.create_arc(
                    cx - outer_r + 3, cy - outer_r + 3,
                    cx + outer_r - 3, cy + outer_r - 3,
                    start=tk_start, extent=extent, style=tk.PIESLICE,
                    fill="#181d27", outline="#10131a", width=1,
                )
                self.sector_ids.append(arc_id)

            mid_r = outer_r * 0.62
            self.canvas.create_oval(
                cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
                outline="#252c38", width=1, dash=(3, 3),
            )

        self.canvas.create_oval(
            cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r,
            fill="#0d1016", outline="#4a5568", width=1.5,
        )
        arrow_h = max(5.0, inner_r * 0.55)
        arrow_w = max(4.0, inner_r * 0.40)
        self.canvas.create_polygon(
            cx, cy - arrow_h,
            cx - arrow_w, cy + arrow_h * 0.6,
            cx, cy + arrow_h * 0.25,
            cx + arrow_w, cy + arrow_h * 0.6,
            fill="#00e676", outline="",
        )

    def sync(self, enabled: bool, levels: List[float], shape: str):
        is_visible = bool(self.win.winfo_viewable())
        if enabled and not is_visible:
            self.win.deiconify()
        elif not enabled and is_visible:
            self.win.withdraw()

        if not enabled:
            return

        self.rebuild_geometry(shape)
        for arc_id, lvl in zip(self.sector_ids, levels):
            self.canvas.itemconfig(arc_id, fill=level_to_color(lvl))
