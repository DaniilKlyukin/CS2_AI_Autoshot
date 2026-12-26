import tkinter as tk
from tkinter import messagebox, ttk

from src.domain.models import EngineStatus


class MainTab:
    def __init__(self, parent, cfg, autoshot, on_save_config):
        self.cfg = cfg
        self.autoshot = autoshot
        self.on_save_config = on_save_config

        info_frame = ttk.LabelFrame(parent, text="Состояние системы", padding=10)
        info_frame.pack(fill="x", pady=(0, 10))

        self.lbl_ui_status = ttk.Label(info_frame, text="Инициализация...", font=("Segoe UI", 10, "bold"))
        self.lbl_ui_status.pack(anchor="w")

        self.lbl_ui_model = ttk.Label(info_frame, text="Модель: -")
        self.lbl_ui_model.pack(anchor="w", pady=(4, 0))

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill="x", pady=(0, 10))

        self.btn_auto = ttk.Button(btn_row, text="AutoShot: OFF", command=self.autoshot.toggle_assist)
        self.btn_auto.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_aim = ttk.Button(btn_row, text="Aim: OFF", command=self.autoshot.toggle_aim)
        self.btn_aim.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_target = ttk.Button(btn_row, text="Цель: CT", command=self.autoshot.switch_enemy)
        self.btn_target.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_boxes = ttk.Button(btn_row, text="Рамки ИИ: OFF", command=self.autoshot.toggle_boxes)
        self.btn_boxes.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_debug = ttk.Button(btn_row, text="Окно кропа: OFF", command=self.autoshot.toggle_debug)
        self.btn_debug.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_hud = ttk.Button(btn_row, text="HUD: ON", command=self.autoshot.toggle_hud)
        self.btn_hud.pack(side="left", expand=True, fill="x", padx=2)

        tune_frame = ttk.LabelFrame(parent, text="Тонкая настройка (работает на лету)", padding=10)
        tune_frame.pack(fill="x", pady=(0, 10))

        self.var_conf = tk.DoubleVar(value=cfg.model.conf_threshold)
        self.var_cool = tk.DoubleVar(value=cfg.autoshot.activate_cooldown)
        self.var_shrink_x = tk.DoubleVar(value=cfg.autoshot.hitbox_shrink_x)

        from src.ui.widgets import LabeledSlider

        LabeledSlider(tune_frame, "Порог уверенности (conf):", self.var_conf, 0.20, 0.85, 0.01, self._apply_tuning)
        LabeledSlider(tune_frame, "Пауза между выстрелами (сек):", self.var_cool, 0.04, 0.50, 0.01, self._apply_tuning)
        LabeledSlider(tune_frame, "Сужение бокса по бокам:", self.var_shrink_x, 0.0, 0.30, 0.01, self._apply_tuning)

        zone_row = ttk.Frame(tune_frame)
        zone_row.pack(fill="x", pady=(0, 6))
        ttk.Label(zone_row, text="Зона срабатывания:", width=22).pack(side="left")
        self.var_focus_zone = tk.StringVar(value=cfg.autoshot.focus_zone)
        cb_zone = ttk.Combobox(zone_row, textvariable=self.var_focus_zone, values=["torso", "head", "full"], state="readonly", width=10)
        cb_zone.pack(side="left", padx=4)
        cb_zone.bind("<<ComboboxSelected>>", lambda _e: self._apply_tuning())
        ttk.Label(zone_row, text="(torso=Торс+Голова, head=Голова, full=Весь бокс)", foreground="#666666").pack(side="left", padx=4)

        self.var_stop_move = tk.BooleanVar(value=cfg.autoshot.stop_on_move)
        ttk.Checkbutton(
            tune_frame,
            text="Не стрелять на бегу (пока зажаты W / A / S / D)",
            variable=self.var_stop_move,
            command=self._apply_tuning,
        ).pack(anchor="w", pady=(2, 4))

        self.var_confirm = tk.IntVar(value=cfg.autoshot.confirm_frames)
        LabeledSlider(tune_frame, "Подтверждение (кадров подряд):", self.var_confirm, 1, 4, 1, self._apply_tuning)

        self.var_view_gain = tk.DoubleVar(value=cfg.aim.view_gain)
        LabeledSlider(tune_frame, "View gain (кадровых px на единицу мыши):", self.var_view_gain, 0.05, 3.0, 0.01, self._apply_tuning)

        self.var_comp_mouse = tk.BooleanVar(value=cfg.aim.compensate_mouse_during_inference)
        ttk.Checkbutton(
            tune_frame,
            text="Компенсация мыши во время инференса",
            variable=self.var_comp_mouse,
            command=self._apply_tuning,
        ).pack(anchor="w", pady=(2, 4))

        self.var_alpha_pos = tk.DoubleVar(value=self.autoshot._tracker.alpha_pos)
        LabeledSlider(tune_frame, "Плавность трекера (alpha_pos):", self.var_alpha_pos, 0.2, 1.0, 0.05, self._apply_tuning)

        self.var_latency = tk.IntVar(value=cfg.aim.latency_frames)
        LabeledSlider(tune_frame, "Задержка пайплайна (кадров):", self.var_latency, 0, 2, 1, self._apply_tuning)

        self.var_scan_radius = tk.DoubleVar(value=cfg.aim.scan_radius)
        LabeledSlider(tune_frame, "Радиус сканирования (px):", self.var_scan_radius, 50.0, 500.0, 10.0, self._apply_tuning)

        self.var_smooth = tk.DoubleVar(value=cfg.aim.smooth)
        LabeledSlider(tune_frame, "Сглаживание наведения (smooth):", self.var_smooth, 0.05, 1.0, 0.05, self._apply_tuning)

        self.var_speed_scale = tk.DoubleVar(value=cfg.aim.speed_scale)
        LabeledSlider(tune_frame, "Множитель скорости (speed_scale):", self.var_speed_scale, 0.1, 2.0, 0.1, self._apply_tuning)

        self.var_deadzone = tk.DoubleVar(value=cfg.aim.deadzone_px)
        LabeledSlider(tune_frame, "Мёртвая зона (deadzone_px):", self.var_deadzone, 0.0, 5.0, 0.5, self._apply_tuning)

        calib_frame = ttk.LabelFrame(parent, text="Калибровка view_gain", padding=10)
        calib_frame.pack(fill="x", pady=(0, 10))

        self.lbl_est_gain = ttk.Label(calib_frame, text="est: --")
        self.lbl_est_gain.pack(side="left", padx=(0, 10))

        sens_row = ttk.Frame(calib_frame)
        sens_row.pack(side="left")
        ttk.Label(sens_row, text="Сенса в игре:").pack(side="left", padx=(0, 4))
        self.ent_sens = ttk.Entry(sens_row, width=6)
        self.ent_sens.insert(0, "1.0")
        self.ent_sens.pack(side="left", padx=(0, 4))
        ttk.Button(sens_row, text="Подставить (0.369 × sens)", command=self._calc_view_gain).pack(side="left")

        actions_frame = ttk.Frame(parent)
        actions_frame.pack(fill="x", pady=6)
        ttk.Button(actions_frame, text="Перезагрузить модель", command=self._reload_model).pack(side="left", padx=(0, 6))
        ttk.Button(actions_frame, text="Сохранить параметры в config.yaml", command=self._save).pack(side="left")

    def _apply_tuning(self):
        cfg = self.cfg
        cfg.model.conf_threshold = round(float(self.var_conf.get()), 2)
        cfg.autoshot.activate_cooldown = round(float(self.var_cool.get()), 2)
        cfg.autoshot.hitbox_shrink_x = round(float(self.var_shrink_x.get()), 2)
        cfg.autoshot.focus_zone = self.var_focus_zone.get()
        cfg.autoshot.stop_on_move = bool(self.var_stop_move.get())
        cfg.autoshot.confirm_frames = int(self.var_confirm.get())
        cfg.aim.view_gain = round(float(self.var_view_gain.get()), 3)
        cfg.aim.compensate_mouse_during_inference = bool(self.var_comp_mouse.get())
        cfg.aim.latency_frames = int(self.var_latency.get())
        cfg.aim.scan_radius = round(float(self.var_scan_radius.get()), 1)
        cfg.aim.smooth = round(float(self.var_smooth.get()), 2)
        cfg.aim.speed_scale = round(float(self.var_speed_scale.get()), 2)
        cfg.aim.deadzone_px = round(float(self.var_deadzone.get()), 2)
        self.autoshot.set_tracker_alpha_pos(float(self.var_alpha_pos.get()))

    def _calc_view_gain(self):
        try:
            sens = float(self.ent_sens.get())
        except ValueError:
            return
        est = round(0.369 * sens, 3)
        self.var_view_gain.set(est)
        self._apply_tuning()

    def _sync_est_gain(self):
        est = self.autoshot._aim.estimated_view_gain
        if est is not None:
            self.lbl_est_gain.config(text=f"est: {est:.3f}")
        else:
            self.lbl_est_gain.config(text="est: --")

    def _reload_model(self):
        ok = self.autoshot.reload_detector()
        if ok:
            messagebox.showinfo("Модель", f"Загружена: {self.autoshot.model_info}")
        else:
            messagebox.showwarning("Модель", f"Не удалось загрузить модель: {self.autoshot.model_info}")

    def _save(self):
        self.on_save_config()
        messagebox.showinfo("Сохранено", "Параметры сохранены в config.yaml")

    def sync_status(self, st: EngineStatus):
        self.lbl_ui_status.config(text=f"AutoShot: {'ВКЛ' if st.auto_check else 'ВЫКЛ'} | Aim: {'ВКЛ' if st.aim_enabled else 'ВЫКЛ'} | Кроп: {st.crop_size}x{st.crop_size}")
        self.lbl_ui_model.config(text=f"Модель: {st.model_info} | Задержка: {st.latency_ms:.1f} мс")
        self.btn_auto.config(text=f"AutoShot: {'ON' if st.auto_check else 'OFF'}")
        self.btn_aim.config(text=f"Aim: {'ON' if st.aim_enabled else 'OFF'}")
        target_map = {0: "Цель: CT", 1: "Цель: T", -1: "Цель: ВСЕ"}
        self.btn_target.config(text=target_map.get(st.target_class, "Цель: ВСЕ"))
        self.btn_boxes.config(text=f"Рамки ИИ: {'ON' if st.show_boxes else 'OFF'}")
        self.btn_debug.config(text=f"Окно кропа: {'ON' if st.show_predictions else 'OFF'}")
        self.btn_hud.config(text=f"HUD: {'ON' if st.hud_visible else 'OFF'}")
        self._sync_est_gain()
