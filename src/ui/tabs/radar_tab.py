import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

from src.domain.models import SoundRadarConfig
from src.ui.widgets import LabeledSlider


class RadarTab:
    def __init__(self, parent, cfg: SoundRadarConfig, radar, toggle_radar, overlay, on_save_config):
        self.cfg = cfg
        self.radar = radar
        self.toggle_radar = toggle_radar
        self.overlay = overlay
        self.on_save_config = on_save_config

        top = ttk.LabelFrame(parent, text="Локатор по звукам (WASAPI Loopback)", padding=10)
        top.pack(fill="x", pady=(0, 8))

        self.btn_radar_toggle = ttk.Button(
            top,
            text=f"Звуковой радар: {'ВКЛ' if cfg.enabled else 'ВЫКЛ'}",
            command=self.toggle_radar,
        )
        self.btn_radar_toggle.pack(fill="x", pady=(0, 6))

        shape_row = ttk.Frame(top)
        shape_row.pack(fill="x", pady=(0, 6))
        ttk.Label(shape_row, text="Форма радара:").pack(side="left")
        self.var_radar_shape = tk.StringVar(value=cfg.shape_mode)
        cb_shape = ttk.Combobox(shape_row, textvariable=self.var_radar_shape, values=["auto", "semicircle", "circle"], state="readonly", width=14)
        cb_shape.pack(side="left", padx=6)
        cb_shape.bind("<<ComboboxSelected>>", lambda _e: self._apply_radar_cfg())
        ttk.Label(shape_row, text="(auto = 180° на стерео / 360° на 7.1)", foreground="#666666").pack(side="left")

        self.lbl_radar_dev = ttk.Label(top, text=f"Устройство: {radar.audio_port.device_info_text}")
        self.lbl_radar_dev.pack(anchor="w")

        self.lbl_radar_channels = ttk.Label(top, text="Каналы: -", font=("Consolas", 8))
        self.lbl_radar_channels.pack(anchor="w", pady=(2, 0))

        ttk.Label(
            top,
            text="Совет: на обычном стерео (2.0) работает направление Лево/Центр/Право.\n"
                 "Для 360° (включая спину) включите в Windows/драйвере режим звука 5.1 или 7.1.",
            foreground="#666666",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(4, 0))

        tune = ttk.LabelFrame(parent, text="Внешний вид и чувствительность", padding=10)
        tune.pack(fill="x", pady=(0, 8))

        self.var_radar_size = tk.IntVar(value=cfg.size)
        self.var_radar_sectors = tk.IntVar(value=cfg.sectors)
        self.var_radar_sens = tk.DoubleVar(value=cfg.sensitivity)
        self.var_radar_noise = tk.DoubleVar(value=cfg.noise_floor)
        self.var_radar_decay = tk.DoubleVar(value=cfg.decay)
        self.var_radar_alpha = tk.DoubleVar(value=cfg.opacity)

        LabeledSlider(tune, "Размер круга (px):", self.var_radar_size, 100, 400, 10, self._apply_radar_cfg)
        LabeledSlider(tune, "Количество секторов:", self.var_radar_sectors, 4, 32, 2, self._apply_radar_cfg)
        LabeledSlider(tune, "Чувствительность (яркость):", self.var_radar_sens, 0.5, 8.0, 0.1, self._apply_radar_cfg)
        LabeledSlider(tune, "Порог тишины (шум):", self.var_radar_noise, 0.001, 0.06, 0.001, self._apply_radar_cfg)
        LabeledSlider(tune, "Плавность затухания:", self.var_radar_decay, 0.60, 0.95, 0.01, self._apply_radar_cfg)
        LabeledSlider(tune, "Прозрачность радара:", self.var_radar_alpha, 0.35, 1.0, 0.05, self._apply_radar_cfg)

        self.var_radar_mute_own = tk.BooleanVar(value=cfg.ignore_own_shots)
        ttk.Checkbutton(
            tune,
            text="Фильтр своих выстрелов (игнорировать звук при нажатии ЛКМ)",
            variable=self.var_radar_mute_own,
            command=self._apply_radar_cfg,
        ).pack(anchor="w", pady=(4, 2))

        self.var_radar_mute_ms = tk.IntVar(value=cfg.own_shot_mute_ms)
        LabeledSlider(tune, "Пауза фильтра после выстрела (мс):", self.var_radar_mute_ms, 100, 500, 25, self._apply_radar_cfg)

        ttk.Button(parent, text="Сохранить настройки радара в config.yaml", command=self._save).pack(anchor="w")

    def _apply_radar_cfg(self):
        sr = self.cfg
        sr.shape_mode = self.var_radar_shape.get()
        sr.size = int(self.var_radar_size.get())
        sr.sectors = int(self.var_radar_sectors.get())
        sr.sensitivity = round(float(self.var_radar_sens.get()), 2)
        sr.noise_floor = round(float(self.var_radar_noise.get()), 3)
        sr.decay = round(float(self.var_radar_decay.get()), 2)
        sr.opacity = round(float(self.var_radar_alpha.get()), 2)
        sr.ignore_own_shots = bool(self.var_radar_mute_own.get())
        sr.own_shot_mute_ms = int(self.var_radar_mute_ms.get())
        self.overlay.set_opacity(sr.opacity)
        shape = sr.shape_mode if sr.shape_mode in ("circle", "semicircle") else ("semicircle" if sr.shape_mode == "semicircle" else "circle")
        self.overlay.rebuild_geometry(shape)

    def _save(self):
        self.on_save_config()
        messagebox.showinfo("Сохранено", "Настройки радара сохранены в config.yaml")

    def sync(self, radar_visible: bool, levels, active_shape: str):
        self.btn_radar_toggle.config(text=f"Звуковой радар: {'ВКЛ' if radar_visible else 'ВЫКЛ'}")
        self.lbl_radar_dev.config(text=f"Устройство: {self.radar.audio_port.device_info_text}")
        self.lbl_radar_channels.config(text=f"Каналы: {self.radar.audio_port.channel_debug_text or '-'}")
