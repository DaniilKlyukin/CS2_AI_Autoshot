import threading
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

from src.application.hotkey_binder import HOTKEY_FIELDS
from src.domain.models import HotkeysConfig
from src.ui.widgets import LabeledSlider


class HotkeysTab:
    HOTKEY_LABELS = [
        ("toggle_autoshot", "Вкл/Выкл автовыстрел"),
        ("switch_enemy", "Сменить цель (CT / T)"),
        ("hold_trigger", "Выстрел по удержанию"),
        ("toggle_debug", "Рамки ИИ поверх игры"),
        ("toggle_hud", "Скрыть/Показать HUD"),
        ("toggle_panel", "Скрыть/Показать меню"),
        ("screenshot", "Разовый скриншот (raw)"),
        ("toggle_record", "Старт/Пауза записи"),
        ("switch_record_mode", "Папка записи (CT/T/Mix)"),
        ("toggle_radar", "Вкл/Выкл звуковой радар"),
        ("toggle_aim", "Вкл/Выкл Аим-ассистент"),
    ]

    def __init__(self, parent, cfg: HotkeysConfig, ui_cfg, binder, input_port, on_reset, on_hotkeys_changed, on_save_config):
        self.cfg = cfg
        self.ui_cfg = ui_cfg
        self.binder = binder
        self.input_port = input_port
        self.on_reset = on_reset
        self.on_hotkeys_changed = on_hotkeys_changed
        self.on_save_config = on_save_config

        hk_frame = ttk.LabelFrame(parent, text="Назначение горячих клавиш (ESC — отмена)", padding=10)
        hk_frame.pack(fill="x", pady=(0, 8))

        self.hotkey_buttons = {}
        for field_name, title in self.HOTKEY_LABELS:
            row = ttk.Frame(hk_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=title, width=28).pack(side="left")
            cur_key = getattr(cfg, field_name)
            btn = ttk.Button(row, text=cur_key.upper(), width=16,
                             command=lambda f=field_name: self._rebind(f))
            btn.pack(side="right")
            self.hotkey_buttons[field_name] = btn

        hud_frame = ttk.LabelFrame(parent, text="Настройки HUD-оверлея", padding=10)
        hud_frame.pack(fill="x", pady=(0, 8))

        self.var_opacity = tk.DoubleVar(value=ui_cfg.hud_opacity)
        LabeledSlider(hud_frame, "Прозрачность оверлея:", self.var_opacity, 0.35, 1.0, 0.05, self._on_opacity_change)

        bottom = ttk.Frame(parent)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Сбросить клавиши", command=self._reset).pack(side="left", padx=(0, 6))
        ttk.Button(bottom, text="Сохранить всё в config.yaml", command=self._save).pack(side="left")

    def _rebind(self, field_name: str):
        btn = self.hotkey_buttons[field_name]
        btn.config(text="Нажмите клавишу...")
        self.input_port.is_binding_hotkey = True

        def worker():
            try:
                status, key_name, new_cfg = self.binder.bind_key(field_name, self.cfg)
            finally:
                self.input_port.is_binding_hotkey = False
            btn.after(0, lambda: self._finish(field_name, btn, status, key_name, new_cfg))

        threading.Thread(target=worker, daemon=True).start()

    def _finish(self, field_name, btn, status, key_name, new_cfg):
        if status == "cancelled":
            btn.config(text=getattr(self.cfg, field_name).upper())
            return
        if status == "conflict":
            messagebox.showwarning("Конфликт клавиш", f"Клавиша '{key_name.upper()}' уже занята!")
            btn.config(text=getattr(self.cfg, field_name).upper())
            return
        self.cfg = new_cfg
        self.on_hotkeys_changed(new_cfg)
        btn.config(text=key_name.upper())

    def _reset(self):
        defaults = HotkeysConfig()
        self.cfg = defaults
        self.on_hotkeys_changed(defaults)
        for field_name, _ in self.HOTKEY_LABELS:
            val = getattr(defaults, field_name)
            self.hotkey_buttons[field_name].config(text=val.upper())

    def _on_opacity_change(self):
        val = round(float(self.var_opacity.get()), 2)
        self.ui_cfg.hud_opacity = val

    def _save(self):
        self.on_save_config()
        messagebox.showinfo("Сохранено", "Настройки сохранены в config.yaml")
