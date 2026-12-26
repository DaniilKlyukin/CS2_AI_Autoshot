import tkinter as tk

from src.domain.models import EngineStatus, HotkeysConfig, RECORD_MODES


class HudOverlay:
    """Прозрачный перетаскиваемый HUD-оверлей поверх всех окон."""

    def __init__(self, root: tk.Tk, ui_cfg):
        self.ui_cfg = ui_cfg
        self.win = tk.Toplevel(root)
        self.win.title("CS2 HUD")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", ui_cfg.hud_opacity)
        try:
            self.win.attributes("-toolwindow", True)
        except tk.TclError:
            pass

        self.win.configure(bg="#111318")
        self.win.geometry(f"+{ui_cfg.hud_x}+{ui_cfg.hud_y}")

        self._drag_x = 0
        self._drag_y = 0

        container = tk.Frame(self.win, bg="#111318", highlightbackground="#2b303b", highlightthickness=1, padx=10, pady=8)
        container.pack(fill="both", expand=True)

        header = tk.Label(container, text="CS2 AI AUTOSHOT", fg="#8b949e", bg="#111318", font=("Segoe UI", 8, "bold"))
        header.pack(anchor="w")

        self.lbl_auto = tk.Label(container, text="AUTOSHOT: OFF", fg="#8b949e", bg="#111318", font=("Consolas", 10, "bold"))
        self.lbl_auto.pack(anchor="w", pady=(2, 0))

        self.lbl_aim = tk.Label(container, text="AIM: OFF", fg="#8b949e", bg="#111318", font=("Consolas", 10, "bold"))
        self.lbl_aim.pack(anchor="w", pady=(2, 0))

        self.lbl_target = tk.Label(container, text="ЦЕЛЬ: CT", fg="#40c4ff", bg="#111318", font=("Consolas", 10, "bold"))
        self.lbl_target.pack(anchor="w")

        self.lbl_rec = tk.Label(container, text="ЗАПИСЬ: PAUSE (ct_only) [0]", fg="#8b949e", bg="#111318", font=("Consolas", 9))
        self.lbl_rec.pack(anchor="w")

        self.lbl_dbg = tk.Label(container, text="DEBUG: OFF", fg="#8b949e", bg="#111318", font=("Consolas", 9))
        self.lbl_dbg.pack(anchor="w")

        self.lbl_model = tk.Label(container, text="МОДЕЛЬ: -", fg="#b0bec5", bg="#111318", font=("Consolas", 8))
        self.lbl_model.pack(anchor="w", pady=(2, 4))

        sep = tk.Frame(container, bg="#2b303b", height=1)
        sep.pack(fill="x", pady=3)

        self.lbl_keys = tk.Label(container, text="", fg="#9ea7b3", bg="#111318", justify="left", font=("Consolas", 8))
        self.lbl_keys.pack(anchor="w")

        for widget in (self.win, container, header, self.lbl_auto, self.lbl_aim, self.lbl_target,
                       self.lbl_rec, self.lbl_dbg, self.lbl_model, self.lbl_keys):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        if not ui_cfg.hud_visible:
            self.win.withdraw()

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.win.winfo_x() + (event.x - self._drag_x)
        y = self.win.winfo_y() + (event.y - self._drag_y)
        self.win.geometry(f"+{x}+{y}")
        self.ui_cfg.hud_x = x
        self.ui_cfg.hud_y = y

    def set_opacity(self, val: float):
        self.win.attributes("-alpha", val)

    def sync(self, status: EngineStatus, hotkeys: HotkeysConfig):
        is_mapped = bool(self.win.winfo_viewable())
        if status.hud_visible and not is_mapped:
            self.win.deiconify()
        elif not status.hud_visible and is_mapped:
            self.win.withdraw()

        if not status.hud_visible:
            return

        zone_map = {"torso": "ТОРС", "head": "ГОЛОВА", "full": "ВЕСЬ"}
        z_txt = zone_map.get(status.aim_zone, status.aim_zone)
        move_txt = " | WASD-STOP" if status.stop_on_move else ""

        if status.auto_check:
            self.lbl_auto.config(text=f"AUTOSHOT: ON ({z_txt}{move_txt})", fg="#00e676")
        elif status.trigger_held:
            self.lbl_auto.config(text=f"AUTOSHOT: HOLD ({z_txt}{move_txt})", fg="#ffd740")
        else:
            self.lbl_auto.config(text=f"AUTOSHOT: OFF ({z_txt}{move_txt})", fg="#78828c")

        if status.aim_enabled:
            self.lbl_aim.config(text="AIM: ON", fg="#00e676")
        else:
            self.lbl_aim.config(text="AIM: OFF", fg="#78828c")

        if status.enemy_class == 0:
            self.lbl_target.config(text="ЦЕЛЬ: CT (Спецназ)", fg="#40c4ff")
        elif status.enemy_class == 1:
            self.lbl_target.config(text="ЦЕЛЬ: T (Террористы)", fg="#ff5252")
        else:
            self.lbl_target.config(text="ЦЕЛЬ: ВСЕ (FFA / DM)", fg="#ffd740")

        folder_name = RECORD_MODES.get(status.record_mode, status.record_mode)
        if status.recording:
            self.lbl_rec.config(text=f"СНИМКИ: AUTO-REC ({folder_name}) [{status.recorded_count}]", fg="#ffd740")
        else:
            self.lbl_rec.config(text=f"СНИМКИ: {folder_name} [{status.recorded_count}]", fg="#b0bec5")

        self.lbl_dbg.config(
            text=f"РАМКИ ИИ: {'ON' if status.show_boxes else 'OFF'}",
            fg="#00e676" if status.show_boxes else "#78828c",
        )

        if status.model_loaded:
            self.lbl_model.config(text=f"{status.model_info} | {status.latency_ms:.1f} ms", fg="#b0bec5")
        else:
            self.lbl_model.config(text=status.model_info, fg="#ffab40")

        aim_key = hotkeys.toggle_aim.upper() if hasattr(hotkeys, 'toggle_aim') and hotkeys.toggle_aim else "F11"
        keys_text = (
            f"[{hotkeys.toggle_autoshot.upper()}] Авто   [{aim_key}] Аим\n"
            f"[{hotkeys.switch_enemy.upper()}] Цель   [{hotkeys.toggle_debug.upper()}] Рамки\n"
            f"[{hotkeys.hold_trigger.upper()}] Зажим  [{hotkeys.screenshot.upper()}] Снимок\n"
            f"[{hotkeys.toggle_record.upper()}] АвтоЗап [{hotkeys.switch_record_mode.upper()}] Папка\n"
            f"[{hotkeys.toggle_radar.upper()}] Радар  [{hotkeys.toggle_hud.upper()}] HUD\n"
            f"[{hotkeys.toggle_panel.upper()}] Меню"
        )
        self.lbl_keys.config(text=keys_text)
