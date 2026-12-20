import os
import shutil
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import torch
from ultralytics import YOLO

import keyboard

from src.autoshot import AutoshotController, EngineStatus, RECORD_MODES
from src.box_overlay import BoxOverlay
from src.config import AppConfig, HotkeysConfig, load_config, save_config
from src.dataset_ops import (
    pack_dataset_zip,
    run_autolabel,
    run_convert_legacy_masks,
    run_prepare_dataset,
)
from src.sound_radar import SoundRadarEngine, SoundRadarOverlay
from src.video_ops import run_extract_from_video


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
]


class HudOverlay:
    """Прозрачный перетаскиваемый HUD-оверлей поверх всех окон."""

    def __init__(self, root: tk.Tk, cfg: AppConfig):
        self.cfg = cfg
        self.win = tk.Toplevel(root)
        self.win.title("CS2 HUD")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", cfg.ui.hud_opacity)
        try:
            self.win.attributes("-toolwindow", True)
        except tk.TclError:
            pass

        self.win.configure(bg="#111318")
        self.win.geometry(f"+{cfg.ui.hud_x}+{cfg.ui.hud_y}")

        self._drag_x = 0
        self._drag_y = 0

        container = tk.Frame(self.win, bg="#111318", highlightbackground="#2b303b", highlightthickness=1, padx=10, pady=8)
        container.pack(fill="both", expand=True)

        header = tk.Label(container, text="CS2 AI AUTOSHOT", fg="#8b949e", bg="#111318", font=("Segoe UI", 8, "bold"))
        header.pack(anchor="w")

        self.lbl_auto = tk.Label(container, text="AUTOSHOT: OFF", fg="#8b949e", bg="#111318", font=("Consolas", 10, "bold"))
        self.lbl_auto.pack(anchor="w", pady=(2, 0))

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

        # Перетаскивание оверлея за любое место
        for widget in (self.win, container, header, self.lbl_auto, self.lbl_target,
                       self.lbl_rec, self.lbl_dbg, self.lbl_model, self.lbl_keys):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        if not cfg.ui.hud_visible:
            self.win.withdraw()

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.win.winfo_x() + (event.x - self._drag_x)
        y = self.win.winfo_y() + (event.y - self._drag_y)
        self.win.geometry(f"+{x}+{y}")
        self.cfg.ui.hud_x = x
        self.cfg.ui.hud_y = y

    def set_opacity(self, val: float):
        self.win.attributes("-alpha", val)

    def sync(self, status: EngineStatus, hotkeys: HotkeysConfig):
        # Показ / скрытие
        is_mapped = bool(self.win.winfo_viewable())
        if status.hud_visible and not is_mapped:
            self.win.deiconify()
        elif not status.hud_visible and is_mapped:
            self.win.withdraw()

        if not status.hud_visible:
            return

        if status.auto_check:
            zone_map = {"torso": "ТОРС", "head": "ГОЛОВА", "full": "ВЕСЬ"}
            z_txt = zone_map.get(status.aim_zone, status.aim_zone)
            move_txt = " | WASD-STOP" if status.stop_on_move else ""
            self.lbl_auto.config(text=f"AUTOSHOT: ON ({z_txt}{move_txt})", fg="#00e676")
        else:
            zone_map = {"torso": "ТОРС", "head": "ГОЛОВА", "full": "ВЕСЬ"}
            z_txt = zone_map.get(status.aim_zone, status.aim_zone)
            move_txt = " | WASD-STOP" if status.stop_on_move else ""
            self.lbl_auto.config(text=f"AUTOSHOT: OFF ({z_txt}{move_txt})", fg="#78828c")

        if status.enemy_class == 0:
            self.lbl_target.config(text="ЦЕЛЬ: CT (Спецназ)", fg="#40c4ff")
        else:
            self.lbl_target.config(text="ЦЕЛЬ: T (Террористы)", fg="#ff5252")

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

        keys_text = (
            f"[{hotkeys.toggle_autoshot.upper()}] Авто   [{hotkeys.switch_enemy.upper()}] Цель\n"
            f"[{hotkeys.hold_trigger.upper()}] Зажим  [{hotkeys.toggle_debug.upper()}] Рамки\n"
            f"[{hotkeys.screenshot.upper()}] Снимок [{hotkeys.switch_record_mode.upper()}] Папка\n"
            f"[{hotkeys.toggle_record.upper()}] АвтоЗап [{hotkeys.toggle_radar.upper()}] Радар\n"
            f"[{hotkeys.toggle_hud.upper()}] HUD    [{hotkeys.toggle_panel.upper()}] Меню"
        )
        self.lbl_keys.config(text=keys_text)


class AutoshotAppUI:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.controller = AutoshotController(self.cfg)

        self.root = tk.Tk()
        self.root.title("CS2 AI Autoshot — Панель управления")
        self.root.geometry("740x650")
        self.root.minsize(700, 600)
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_style()
        self.hud = HudOverlay(self.root, self.cfg)
        self.box_overlay = BoxOverlay(self.root, self.controller.capture.region)
        self.radar_engine = SoundRadarEngine(self.cfg.sound_radar)
        self.radar_overlay = SoundRadarOverlay(self.root, self.cfg.sound_radar)
        self._last_radar_enabled = self.cfg.sound_radar.enabled
        if self.cfg.sound_radar.enabled:
            self.radar_engine.start()

        self.hotkey_buttons = {}
        self._last_panel_visible = True
        self._video_stop_event = threading.Event()
        self._build_ui()

    def _setup_style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        tab_main = ttk.Frame(nb, padding=10)
        tab_data = ttk.Frame(nb, padding=10)
        tab_video = ttk.Frame(nb, padding=10)
        tab_train = ttk.Frame(nb, padding=10)
        tab_keys = ttk.Frame(nb, padding=10)
        tab_radar = ttk.Frame(nb, padding=10)

        nb.add(tab_main, text="Управление")
        nb.add(tab_data, text="Сбор и разметка")
        nb.add(tab_video, text="Видео")
        nb.add(tab_train, text="Обучение")
        nb.add(tab_keys, text="Клавиши и HUD")
        nb.add(tab_radar, text="Радар")

        self._build_tab_main(tab_main)
        self._build_tab_data(tab_data)
        self._build_tab_video(tab_video)
        self._build_tab_train(tab_train)
        self._build_tab_keys(tab_keys)
        self._build_tab_radar(tab_radar)

    # ---------------- Вкладка 1: Управление ----------------
    def _build_tab_main(self, parent):
        info_frame = ttk.LabelFrame(parent, text="Состояние системы", padding=10)
        info_frame.pack(fill="x", pady=(0, 10))

        self.lbl_ui_status = ttk.Label(info_frame, text="Инициализация...", font=("Segoe UI", 10, "bold"))
        self.lbl_ui_status.pack(anchor="w")

        self.lbl_ui_model = ttk.Label(info_frame, text="Модель: -")
        self.lbl_ui_model.pack(anchor="w", pady=(4, 0))

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill="x", pady=(0, 10))

        self.btn_auto = ttk.Button(btn_row, text="AutoShot: OFF", command=self.controller.toggle_autoshot)
        self.btn_auto.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_target = ttk.Button(btn_row, text="Цель: CT", command=self.controller.switch_enemy)
        self.btn_target.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_boxes = ttk.Button(btn_row, text="Рамки ИИ: OFF", command=self.controller.toggle_boxes)
        self.btn_boxes.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_debug = ttk.Button(btn_row, text="Окно кропа: OFF", command=self.controller.toggle_debug)
        self.btn_debug.pack(side="left", expand=True, fill="x", padx=2)

        self.btn_hud = ttk.Button(btn_row, text="HUD: ON", command=self.controller.toggle_hud)
        self.btn_hud.pack(side="left", expand=True, fill="x", padx=2)

        tune_frame = ttk.LabelFrame(parent, text="Тонкая настройка (работает на лету)", padding=10)
        tune_frame.pack(fill="x", pady=(0, 10))

        self.var_conf = tk.DoubleVar(value=self.cfg.model.conf_threshold)
        self.var_cool = tk.DoubleVar(value=self.cfg.autoshot.shoot_cooldown)
        self.var_shrink_x = tk.DoubleVar(value=self.cfg.autoshot.hitbox_shrink_x)

        self._add_slider(tune_frame, "Порог уверенности (conf):", self.var_conf, 0.20, 0.85, 0.01, self._apply_tuning)
        self._add_slider(tune_frame, "Пауза между выстрелами (сек):", self.var_cool, 0.04, 0.50, 0.01, self._apply_tuning)
        self._add_slider(tune_frame, "Сужение бокса по бокам:", self.var_shrink_x, 0.0, 0.30, 0.01, self._apply_tuning)

        zone_row = ttk.Frame(tune_frame)
        zone_row.pack(fill="x", pady=(0, 6))
        ttk.Label(zone_row, text="Зона срабатывания:", width=22).pack(side="left")
        self.var_aim_zone = tk.StringVar(value=self.cfg.autoshot.aim_zone)
        cb_zone = ttk.Combobox(
            zone_row,
            textvariable=self.var_aim_zone,
            values=["torso", "head", "full"],
            state="readonly",
            width=10,
        )
        cb_zone.pack(side="left", padx=4)
        cb_zone.bind("<<ComboboxSelected>>", lambda _e: self._apply_tuning())
        ttk.Label(zone_row, text="(torso=Торс+Голова, head=Голова)", foreground="#666666").pack(side="left", padx=4)

        self.var_stop_move = tk.BooleanVar(value=self.cfg.autoshot.stop_on_move)
        ttk.Checkbutton(
            tune_frame,
            text="Не стрелять на бегу (пока зажаты W / A / S / D)",
            variable=self.var_stop_move,
            command=self._apply_tuning,
        ).pack(anchor="w", pady=(2, 4))

        self.var_confirm = tk.IntVar(value=self.cfg.autoshot.confirm_frames)
        self._add_slider(tune_frame, "Подтверждение (кадров подряд):", self.var_confirm, 1, 4, 1, self._apply_tuning)

        actions_frame = ttk.Frame(parent)
        actions_frame.pack(fill="x", pady=6)
        ttk.Button(actions_frame, text="Перезагрузить модель", command=self._reload_model).pack(side="left", padx=(0, 6))
        ttk.Button(actions_frame, text="Сохранить параметры в config.yaml", command=self._save_all_config).pack(side="left")

    def _add_slider(self, parent, label_text, var, from_, to, res, callback):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label_text, width=30).pack(side="left")

        def fmt(v):
            if res >= 1:
                return f"{int(round(float(v)))}"
            if res < 0.01:
                return f"{float(v):.3f}"
            return f"{float(v):.2f}"

        val_lbl = ttk.Label(row, text=fmt(var.get()), width=7)
        val_lbl.pack(side="right")

        def on_change(_v):
            val_lbl.config(text=fmt(var.get()))
            callback()

        tk.Scale(
            row, variable=var, from_=from_, to=to, resolution=res,
            orient="horizontal", showvalue=False, command=on_change,
        ).pack(side="left", fill="x", expand=True, padx=6)

    def _apply_tuning(self):
        self.cfg.model.conf_threshold = round(float(self.var_conf.get()), 2)
        self.cfg.autoshot.shoot_cooldown = round(float(self.var_cool.get()), 2)
        self.cfg.autoshot.hitbox_shrink_x = round(float(self.var_shrink_x.get()), 2)
        self.cfg.autoshot.aim_zone = self.var_aim_zone.get()
        self.cfg.autoshot.stop_on_move = bool(self.var_stop_move.get())
        self.cfg.autoshot.confirm_frames = int(self.var_confirm.get())

    def _apply_rec_cfg(self):
        self.cfg.recorder.image_format = self.var_img_fmt.get()
        try:
            q = int(self.var_img_q.get())
            self.cfg.recorder.image_quality = max(70, min(98, q))
        except Exception:
            pass

    def _reload_model(self):
        ok = self.controller.reload_detector()
        if ok:
            messagebox.showinfo("Модель", f"Загружена: {self.controller.model_info}")
        else:
            messagebox.showwarning("Модель", f"Не удалось загрузить модель: {self.controller.model_info}")

    # ---------------- Вкладка 2: Сбор и разметка ----------------
    def _build_tab_data(self, parent):
        # 1. Запись кадров
        rec_frame = ttk.LabelFrame(parent, text="1. Сбор кадров (1 нажатие F1 = 1 снимок в выбранную папку)", padding=10)
        rec_frame.pack(fill="x", pady=(0, 8))

        r_row1 = ttk.Frame(rec_frame)
        r_row1.pack(fill="x", pady=(0, 6))
        ttk.Button(r_row1, text="Снимок сейчас", command=self.controller.take_manual_screenshot).pack(side="left", padx=(0, 6))
        self.btn_rec = ttk.Button(r_row1, text="Автозапись (F8)", command=self.controller.toggle_recording)
        self.btn_rec.pack(side="left", padx=(0, 6))
        self.btn_rec_mode = ttk.Button(r_row1, text="Папка: ct_only", command=self.controller.switch_record_mode)
        self.btn_rec_mode.pack(side="left", padx=(0, 6))
        ttk.Button(r_row1, text="Открыть raw_session", command=self._open_raw_session).pack(side="left")

        r_row2 = ttk.Frame(rec_frame)
        r_row2.pack(fill="x", pady=(0, 4))
        ttk.Label(r_row2, text="Формат:").pack(side="left")
        self.var_img_fmt = tk.StringVar(value=self.cfg.recorder.image_format)
        cb_fmt = ttk.Combobox(
            r_row2, textvariable=self.var_img_fmt,
            values=["jpg", "webp", "png"], state="readonly", width=7,
        )
        cb_fmt.pack(side="left", padx=(4, 12))
        cb_fmt.bind("<<ComboboxSelected>>", lambda _e: self._apply_rec_cfg())

        ttk.Label(r_row2, text="Качество (jpg/webp):").pack(side="left")
        self.var_img_q = tk.IntVar(value=self.cfg.recorder.image_quality)
        sp_q = ttk.Spinbox(
            r_row2, textvariable=self.var_img_q,
            from_=70, to=98, width=5, command=self._apply_rec_cfg,
        )
        sp_q.pack(side="left", padx=4)
        sp_q.bind("<FocusOut>", lambda _e: self._apply_rec_cfg())

        self.lbl_rec_info = ttk.Label(rec_frame, text="Сохранено за сессию: 0 кадров")
        self.lbl_rec_info.pack(anchor="w", pady=(2, 0))

        # 2. Авторазметка
        auto_frame = ttk.LabelFrame(parent, text="2. Авторазметка кадров (Pseudo-Labeling)", padding=10)
        auto_frame.pack(fill="x", pady=(0, 8))

        a_row1 = ttk.Frame(auto_frame)
        a_row1.pack(fill="x", pady=2)
        ttk.Label(a_row1, text="Папка:", width=8).pack(side="left")
        self.var_al_dir = tk.StringVar(value="dataset/raw_session/ct_only")
        ttk.Entry(a_row1, textvariable=self.var_al_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(a_row1, text="...", width=4, command=self._browse_al_dir).pack(side="left")

        a_row2 = ttk.Frame(auto_frame)
        a_row2.pack(fill="x", pady=4)
        ttk.Label(a_row2, text="Режим:", width=8).pack(side="left")
        self.var_al_mode = tk.StringVar(value="coco_ct")
        ttk.Combobox(
            a_row2, textvariable=self.var_al_mode,
            values=["coco_ct", "coco_t", "custom"], state="readonly", width=12,
        ).pack(side="left", padx=(4, 12))

        ttk.Label(a_row2, text="conf:").pack(side="left")
        self.var_al_conf = tk.DoubleVar(value=0.28)
        ttk.Entry(a_row2, textvariable=self.var_al_conf, width=6).pack(side="left", padx=4)

        self.btn_run_al = ttk.Button(a_row2, text="Запустить авторазметку", command=self._start_autolabel)
        self.btn_run_al.pack(side="right")

        self.progress_al = ttk.Progressbar(auto_frame, mode="determinate")
        self.progress_al.pack(fill="x", pady=(4, 2))
        self.lbl_al_status = ttk.Label(auto_frame, text="Ожидание")
        self.lbl_al_status.pack(anchor="w")

        # 3. Редактирование и сборка
        build_frame = ttk.LabelFrame(parent, text="3. Проверка в X-AnyLabeling и сборка датасета", padding=10)
        build_frame.pack(fill="x")

        x_row = ttk.Frame(build_frame)
        x_row.pack(fill="x", pady=(0, 6))
        ttk.Label(x_row, text="X-AnyLabeling.exe:").pack(side="left")
        self.var_xany = tk.StringVar(value=self.cfg.ui.x_anylabeling_path)
        ttk.Entry(x_row, textvariable=self.var_xany).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(x_row, text="...", width=4, command=self._browse_xany).pack(side="left", padx=(0, 4))
        ttk.Button(x_row, text="Запустить", command=self._launch_xany).pack(side="left")

        ttk.Button(
            build_frame,
            text="Собрать финальный датасет (train / val + data.yaml)",
            command=self._run_prepare_dataset,
        ).pack(fill="x")

        self.var_clear_ds = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            build_frame,
            text="Очищать старые train/val перед сборкой",
            variable=self.var_clear_ds,
        ).pack(anchor="w", pady=(0, 4))

    def _open_raw_session(self):
        path = Path(self.cfg.recorder.output_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def _browse_al_dir(self):
        chosen = filedialog.askdirectory(initialdir=str(Path("dataset").resolve()))
        if chosen:
            self.var_al_dir.set(chosen)

    def _browse_xany(self):
        chosen = filedialog.askopenfilename(filetypes=[("Executable", "*.exe"), ("All files", "*.*")])
        if chosen:
            self.var_xany.set(chosen)
            self.cfg.ui.x_anylabeling_path = chosen

    def _launch_xany(self):
        exe = self.var_xany.get().strip()
        if not exe or not Path(exe).exists():
            messagebox.showwarning("X-AnyLabeling", "Укажите путь к X-AnyLabeling.exe!")
            return
        subprocess.Popen([exe])

    def _start_autolabel(self):
        img_dir = self.var_al_dir.get().strip()
        mode = self.var_al_mode.get()
        try:
            conf = float(str(self.var_al_conf.get()).replace(",", "."))
        except Exception:
            messagebox.showwarning("Авторазметка", "Укажите корректное число в поле conf (например, 0.28).")
            return
        self.btn_run_al.config(state="disabled")
        self.progress_al["value"] = 0
        self.lbl_al_status.config(text="Запуск...")

        def worker():
            try:
                def on_prog(cur, tot, msg):
                    pct = (cur / max(1, tot)) * 100
                    self.root.after(0, lambda: (
                        self.progress_al.configure(value=pct),
                        self.lbl_al_status.configure(text=msg),
                    ))

                total, non_empty = run_autolabel(
                    images_dir=img_dir, mode=mode, conf=conf,
                    imgsz=self.cfg.model.img_size, on_progress=on_prog,
                )
                self.root.after(0, lambda: (
                    self.lbl_al_status.configure(text=f"Готово! Всего: {total}, с игроками: {non_empty}"),
                    self.btn_run_al.configure(state="normal"),
                ))
            except Exception as exc:
                self.root.after(0, lambda: (
                    messagebox.showerror("Ошибка авторазметки", str(exc)),
                    self.lbl_al_status.configure(text="Ошибка"),
                    self.btn_run_al.configure(state="normal"),
                ))

        threading.Thread(target=worker, daemon=True).start()

    def _run_prepare_dataset(self):
        base = Path(self.cfg.recorder.output_dir)
        sources = [str(base / sub) for sub in RECORD_MODES.values()]
        legacy_conv = base / "legacy_converted"
        if legacy_conv.exists():
            sources.append(str(legacy_conv))
        try:
            train_n, val_n, yaml_path = run_prepare_dataset(
                sources,
                out_dataset_dir="dataset",
                clear_existing=bool(self.var_clear_ds.get()),
            )
            messagebox.showinfo(
                "Датасет собран",
                f"Успешно!\ntrain: {train_n} картинок\nval: {val_n} картинок\nКонфиг: {yaml_path}",
            )
        except Exception as exc:
            messagebox.showerror("Ошибка сборки", str(exc))

    # ---------------- Вкладка 3: Горячие клавиши и HUD ----------------
    def _build_tab_keys(self, parent):
        hk_frame = ttk.LabelFrame(parent, text="Назначение горячих клавиш (ESC — отмена)", padding=10)
        hk_frame.pack(fill="x", pady=(0, 8))

        for field_name, title in HOTKEY_LABELS:
            row = ttk.Frame(hk_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=title, width=28).pack(side="left")

            cur_key = getattr(self.cfg.hotkeys, field_name)
            btn = ttk.Button(
                row, text=cur_key.upper(), width=16,
                command=lambda f=field_name: self._rebind_hotkey(f),
            )
            btn.pack(side="right")
            self.hotkey_buttons[field_name] = btn

        hud_frame = ttk.LabelFrame(parent, text="Настройки HUD-оверлея", padding=10)
        hud_frame.pack(fill="x", pady=(0, 8))

        self.var_opacity = tk.DoubleVar(value=self.cfg.ui.hud_opacity)
        self._add_slider(hud_frame, "Прозрачность оверлея:", self.var_opacity, 0.35, 1.0, 0.05, self._on_opacity_change)

        bottom = ttk.Frame(parent)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Сбросить клавиши", command=self._reset_hotkeys).pack(side="left", padx=(0, 6))
        ttk.Button(bottom, text="Сохранить всё в config.yaml", command=self._save_all_config).pack(side="left")

    def _rebind_hotkey(self, field_name: str):
        btn = self.hotkey_buttons[field_name]
        btn.config(text="Нажмите клавишу...")
        self.controller.is_binding_hotkey = True

        def wait_key():
            try:
                while True:
                    ev = keyboard.read_event(suppress=False)
                    if ev.event_type == keyboard.KEY_DOWN:
                        key_name = (ev.name or "").lower()
                        break

                def finish():
                    self.controller.is_binding_hotkey = False
                    if key_name == "esc" or not key_name:
                        old_val = getattr(self.cfg.hotkeys, field_name)
                        btn.config(text=old_val.upper())
                        return

                    # Проверка дублей
                    for other_field, _ in HOTKEY_LABELS:
                        if other_field != field_name and getattr(self.cfg.hotkeys, other_field) == key_name:
                            messagebox.showwarning("Конфликт клавиш", f"Клавиша '{key_name.upper()}' уже занята!")
                            old_val = getattr(self.cfg.hotkeys, field_name)
                            btn.config(text=old_val.upper())
                            return

                    setattr(self.cfg.hotkeys, field_name, key_name)
                    btn.config(text=key_name.upper())

                self.root.after(0, finish)
            except Exception:
                self.controller.is_binding_hotkey = False

        threading.Thread(target=wait_key, daemon=True).start()

    def _reset_hotkeys(self):
        defaults = HotkeysConfig()
        self.cfg.hotkeys = defaults
        for field_name, _ in HOTKEY_LABELS:
            val = getattr(defaults, field_name)
            self.hotkey_buttons[field_name].config(text=val.upper())

    def _on_opacity_change(self):
        val = round(float(self.var_opacity.get()), 2)
        self.cfg.ui.hud_opacity = val
        self.hud.set_opacity(val)

    def _save_all_config(self):
        self.cfg.ui.x_anylabeling_path = self.var_xany.get().strip()
        self.cfg.ui.hud_visible = self.controller.hud_visible
        self.cfg.sound_radar.enabled = self.controller.radar_visible
        save_config(self.cfg, self.config_path)
        messagebox.showinfo("Сохранено", f"Настройки сохранены в {self.config_path}")

    # ---------------- Вкладка 4: Звуковой радар ----------------
    def _build_tab_radar(self, parent):
        top = ttk.LabelFrame(parent, text="Локатор по звукам (WASAPI Loopback)", padding=10)
        top.pack(fill="x", pady=(0, 8))

        self.btn_radar_toggle = ttk.Button(
            top,
            text=f"Звуковой радар: {'ВКЛ' if self.controller.radar_visible else 'ВЫКЛ'}",
            command=self.controller.toggle_radar,
        )
        self.btn_radar_toggle.pack(fill="x", pady=(0, 6))

        shape_row = ttk.Frame(top)
        shape_row.pack(fill="x", pady=(0, 6))
        ttk.Label(shape_row, text="Форма радара:").pack(side="left")
        self.var_radar_shape = tk.StringVar(value=self.cfg.sound_radar.shape_mode)
        cb_shape = ttk.Combobox(
            shape_row,
            textvariable=self.var_radar_shape,
            values=["auto", "semicircle", "circle"],
            state="readonly",
            width=14,
        )
        cb_shape.pack(side="left", padx=6)
        cb_shape.bind("<<ComboboxSelected>>", lambda _e: self._apply_radar_cfg())
        ttk.Label(shape_row, text="(auto = 180° на стерео / 360° на 7.1)", foreground="#666666").pack(side="left")

        self.lbl_radar_dev = ttk.Label(top, text=f"Устройство: {self.radar_engine.device_info_text}")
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

        self.var_radar_size = tk.IntVar(value=self.cfg.sound_radar.size)
        self.var_radar_sectors = tk.IntVar(value=self.cfg.sound_radar.sectors)
        self.var_radar_sens = tk.DoubleVar(value=self.cfg.sound_radar.sensitivity)
        self.var_radar_noise = tk.DoubleVar(value=self.cfg.sound_radar.noise_floor)
        self.var_radar_decay = tk.DoubleVar(value=self.cfg.sound_radar.decay)
        self.var_radar_alpha = tk.DoubleVar(value=self.cfg.sound_radar.opacity)

        self._add_slider(tune, "Размер круга (px):", self.var_radar_size, 100, 400, 10, self._apply_radar_cfg)
        self._add_slider(tune, "Количество секторов:", self.var_radar_sectors, 4, 32, 2, self._apply_radar_cfg)
        self._add_slider(tune, "Чувствительность (яркость):", self.var_radar_sens, 0.5, 8.0, 0.1, self._apply_radar_cfg)
        self._add_slider(tune, "Порог тишины (шум):", self.var_radar_noise, 0.001, 0.06, 0.001, self._apply_radar_cfg)
        self._add_slider(tune, "Плавность затухания:", self.var_radar_decay, 0.60, 0.95, 0.01, self._apply_radar_cfg)
        self._add_slider(tune, "Прозрачность радара:", self.var_radar_alpha, 0.35, 1.0, 0.05, self._apply_radar_cfg)

        self.var_radar_mute_own = tk.BooleanVar(value=self.cfg.sound_radar.ignore_own_shots)
        ttk.Checkbutton(
            tune,
            text="Фильтр своих выстрелов (игнорировать звук при нажатии ЛКМ)",
            variable=self.var_radar_mute_own,
            command=self._apply_radar_cfg,
        ).pack(anchor="w", pady=(4, 2))

        self.var_radar_mute_ms = tk.IntVar(value=self.cfg.sound_radar.own_shot_mute_ms)
        self._add_slider(tune, "Пауза фильтра после выстрела (мс):", self.var_radar_mute_ms, 100, 500, 25, self._apply_radar_cfg)

        ttk.Button(parent, text="Сохранить настройки радара в config.yaml", command=self._save_all_config).pack(anchor="w")

    def _apply_radar_cfg(self):
        sr = self.cfg.sound_radar
        sr.shape_mode = self.var_radar_shape.get()
        sr.size = int(self.var_radar_size.get())
        sr.sectors = int(self.var_radar_sectors.get())
        sr.sensitivity = round(float(self.var_radar_sens.get()), 2)
        sr.noise_floor = round(float(self.var_radar_noise.get()), 3)
        sr.decay = round(float(self.var_radar_decay.get()), 2)
        sr.opacity = round(float(self.var_radar_alpha.get()), 2)
        sr.ignore_own_shots = bool(self.var_radar_mute_own.get())
        sr.own_shot_mute_ms = int(self.var_radar_mute_ms.get())
        self.radar_overlay.set_opacity(sr.opacity)
        self.radar_overlay.rebuild_geometry(self.var_radar_shape.get() if self.var_radar_shape.get() in ("circle","semicircle") else ("semicircle" if sr.shape_mode == "semicircle" else "circle"))

    # ---------------- Вкладка 5: Видео / YouTube ----------------
    def _build_tab_video(self, parent):
        src_frame = ttk.LabelFrame(parent, text="Источник видео (ссылка YouTube или локальный файл)", padding=10)
        src_frame.pack(fill="x", pady=(0, 8))

        r_src = ttk.Frame(src_frame)
        r_src.pack(fill="x", pady=(0, 6))
        ttk.Label(r_src, text="URL / файл:", width=11).pack(side="left")
        self.var_vid_src = tk.StringVar(value="")
        ttk.Entry(r_src, textvariable=self.var_vid_src).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(r_src, text="Выбрать файл...", command=self._browse_video_file).pack(side="left")

        r_out = ttk.Frame(src_frame)
        r_out.pack(fill="x")
        ttk.Label(r_out, text="Сохранять в:", width=11).pack(side="left")
        self.var_vid_out = tk.StringVar(value="dataset/raw_session/mixed")
        ttk.Entry(r_out, textvariable=self.var_vid_out).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(r_out, text="...", width=4, command=self._browse_video_out).pack(side="left", padx=(0, 4))
        ttk.Button(r_out, text="Открыть", command=self._open_video_out).pack(side="left")

        opt_frame = ttk.LabelFrame(parent, text="Параметры нарезки кадров", padding=10)
        opt_frame.pack(fill="x", pady=(0, 8))

        grid = ttk.Frame(opt_frame)
        grid.pack(fill="x", pady=(0, 6))

        self.var_vid_interval = tk.StringVar(value="1.0")
        self.var_vid_start = tk.StringVar(value="0")
        self.var_vid_end = tk.StringVar(value="0")
        self.var_vid_max = tk.StringVar(value="400")
        self.var_vid_diff = tk.StringVar(value="8.0")
        self.var_vid_conf = tk.StringVar(value="0.28")

        fields = [
            ("Интервал (сек):", self.var_vid_interval, 0, 0),
            ("Макс. кадров:", self.var_vid_max, 0, 2),
            ("Начало (сек):", self.var_vid_start, 1, 0),
            ("Конец (0 = всё):", self.var_vid_end, 1, 2),
            ("Фильтр дублей:", self.var_vid_diff, 2, 0),
            ("Порог conf:", self.var_vid_conf, 2, 2),
        ]
        for label, var, row, col in fields:
            ttk.Label(grid, text=label).grid(row=row, column=col, sticky="w", padx=(0 if col == 0 else 18, 6), pady=3)
            ttk.Entry(grid, textvariable=var, width=10).grid(row=row, column=col + 1, sticky="w", pady=3)

        self.var_vid_only_players = tk.BooleanVar(value=True)
        self.var_vid_autolabel = tk.BooleanVar(value=False)
        self.var_vid_keep = tk.BooleanVar(value=False)

        ttk.Checkbutton(
            opt_frame,
            text="Сохранять кадры с игроками (+ ~10% пустых как Hard Negatives)",
            variable=self.var_vid_only_players,
        ).pack(anchor="w", pady=(4, 1))
        ttk.Checkbutton(
            opt_frame,
            text="Сразу создавать .txt разметку (если обучена models/best.pt)",
            variable=self.var_vid_autolabel,
        ).pack(anchor="w", pady=1)
        ttk.Checkbutton(
            opt_frame,
            text="Не удалять скачанное с YouTube видео после обработки",
            variable=self.var_vid_keep,
        ).pack(anchor="w", pady=1)

        ttk.Label(
            opt_frame,
            text="Совет: берите видео в 16:9 (1080p / 1440p), без растянутого 4:3 и большой вебки по центру.",
            foreground="#666666",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(6, 0))

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill="x", pady=(0, 6))
        self.btn_vid_start = ttk.Button(btn_row, text="Загрузить и извлечь кадры", command=self._start_video_extract)
        self.btn_vid_start.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.btn_vid_stop = ttk.Button(btn_row, text="Остановить", command=self._stop_video_extract, width=16, state="disabled")
        self.btn_vid_stop.pack(side="left")

        self.progress_vid = ttk.Progressbar(parent, mode="determinate")
        self.progress_vid.pack(fill="x", pady=(2, 4))
        self.lbl_vid_status = ttk.Label(parent, text="Ожидание")
        self.lbl_vid_status.pack(anchor="w")

    def _browse_video_file(self):
        chosen = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All files", "*.*")]
        )
        if chosen:
            self.var_vid_src.set(chosen)

    def _browse_video_out(self):
        chosen = filedialog.askdirectory(initialdir=str(Path("dataset").resolve()))
        if chosen:
            self.var_vid_out.set(chosen)

    def _open_video_out(self):
        path = Path(self.var_vid_out.get().strip() or "dataset/raw_session/mixed").resolve()
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def _stop_video_extract(self):
        self._video_stop_event.set()
        self.lbl_vid_status.config(text="Остановка...")
        self.btn_vid_stop.config(state="disabled")

    def _start_video_extract(self):
        source = self.var_vid_src.get().strip()
        out_dir = self.var_vid_out.get().strip() or "dataset/raw_session/mixed"
        if not source:
            messagebox.showwarning("Видео", "Вставьте ссылку на YouTube или выберите видеофайл!")
            return

        try:
            interval = float(self.var_vid_interval.get().replace(",", "."))
            start_sec = float(self.var_vid_start.get().replace(",", "."))
            end_sec = float(self.var_vid_end.get().replace(",", "."))
            max_frames = int(self.var_vid_max.get())
            min_diff = float(self.var_vid_diff.get().replace(",", "."))
            conf = float(self.var_vid_conf.get().replace(",", "."))
        except Exception:
            messagebox.showwarning("Видео", "Проверьте числовые параметры нарезки кадров!")
            return

        self._video_stop_event.clear()
        self.btn_vid_start.config(state="disabled")
        self.btn_vid_stop.config(state="normal")
        self.progress_vid["value"] = 0
        self.lbl_vid_status.config(text="Запуск...")

        def worker():
            try:
                def on_prog(cur, tot, msg):
                    pct = (cur / max(1, tot)) * 100.0
                    self.root.after(0, lambda: (
                        self.progress_vid.configure(value=pct),
                        self.lbl_vid_status.configure(text=msg),
                    ))

                saved, dup, empty, stopped = run_extract_from_video(
                    source=source,
                    out_dir=out_dir,
                    fov_crop_ratio=self.cfg.capture.fov_crop_ratio,
                    fixed_crop=self.cfg.capture.fixed_crop_size,
                    resize_to=self.cfg.model.img_size,
                    interval=interval,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    max_frames=max_frames,
                    min_diff=min_diff,
                    only_with_players=bool(self.var_vid_only_players.get()),
                    auto_label=bool(self.var_vid_autolabel.get()),
                    conf=conf,
                    fmt=self.cfg.recorder.image_format,
                    quality=self.cfg.recorder.image_quality,
                    keep_video=bool(self.var_vid_keep.get()),
                    stop_event=self._video_stop_event,
                    on_progress=on_prog,
                )
                prefix = "Остановлено!" if stopped else "Готово!"
                msg = f"{prefix} Сохранено: {saved} (дубли: {dup}, пустых: {empty})"
                self.root.after(0, lambda: (
                    self.lbl_vid_status.configure(text=msg),
                    self.btn_vid_start.configure(state="normal"),
                    self.btn_vid_stop.configure(state="disabled"),
                    self.progress_vid.configure(value=100 if not stopped else self.progress_vid["value"]),
                ))
            except Exception as exc:
                self.root.after(0, lambda: (
                    messagebox.showerror("Ошибка обработки видео", str(exc)),
                    self.lbl_vid_status.configure(text="Ошибка"),
                    self.btn_vid_start.configure(state="normal"),
                    self.btn_vid_stop.configure(state="disabled"),
                ))

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Вкладка: Обучение и экспорт ----------------
    def _build_tab_train(self, parent):
        has_cuda = torch.cuda.is_available()
        dev_text = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})" if has_cuda else "CPU (CUDA не найдена — для обучения лучше Google Colab!)"

        # 1. Конвертер старых масок
        leg_frame = ttk.LabelFrame(parent, text="1. Конвертер старых масок (v1 images/ + masks/ -> YOLO)", padding=10)
        leg_frame.pack(fill="x", pady=(0, 8))

        r1 = ttk.Frame(leg_frame)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="images:", width=8).pack(side="left")
        self.var_leg_img = tk.StringVar(value="legacy/256x256/images")
        ttk.Entry(r1, textvariable=self.var_leg_img).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(r1, text="...", width=4, command=lambda: self._pick_dir(self.var_leg_img)).pack(side="left")

        r2 = ttk.Frame(leg_frame)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="masks:", width=8).pack(side="left")
        self.var_leg_mask = tk.StringVar(value="legacy/256x256/masks")
        ttk.Entry(r2, textvariable=self.var_leg_mask).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(r2, text="...", width=4, command=lambda: self._pick_dir(self.var_leg_mask)).pack(side="left")

        ttk.Button(
            leg_frame,
            text="Конвертировать в dataset/raw_session/legacy_converted",
            command=self._run_legacy_convert,
        ).pack(anchor="w", pady=(6, 0))

        # 2. Обучение / Colab
        tr_frame = ttk.LabelFrame(parent, text="2. Обучение модели (train.py) / Архив для Google Colab", padding=10)
        tr_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(tr_frame, text=f"Устройство обучения: {dev_text}", foreground="#008000" if has_cuda else "#b26a00").pack(
            anchor="w", pady=(0, 6)
        )

        g = ttk.Frame(tr_frame)
        g.pack(fill="x", pady=(0, 6))

        ttk.Label(g, text="Базовая модель:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.var_tr_model = tk.StringVar(value=self.cfg.train.base_model)
        ttk.Combobox(
            g, textvariable=self.var_tr_model, values=["yolo26s.pt", "yolo26n.pt", "yolo11s.pt"], width=14
        ).grid(row=0, column=1, sticky="w", pady=2)

        ttk.Label(g, text="Эпохи:").grid(row=0, column=2, sticky="w", padx=(18, 6), pady=2)
        self.var_tr_epochs = tk.StringVar(value=str(self.cfg.train.epochs))
        ttk.Entry(g, textvariable=self.var_tr_epochs, width=8).grid(row=0, column=3, sticky="w", pady=2)

        ttk.Label(g, text="Batch:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        self.var_tr_batch = tk.StringVar(value=str(self.cfg.train.batch))
        ttk.Entry(g, textvariable=self.var_tr_batch, width=8).grid(row=1, column=1, sticky="w", pady=2)

        btn_tr_row = ttk.Frame(tr_frame)
        btn_tr_row.pack(fill="x", pady=(4, 2))
        self.btn_train_start = ttk.Button(btn_tr_row, text="Запустить обучение локально", command=self._start_train)
        self.btn_train_start.pack(side="left", expand=True, fill="x", padx=(0, 6))
        ttk.Button(btn_tr_row, text="Сделать dataset.zip для Colab", command=self._pack_for_colab).pack(
            side="left", expand=True, fill="x"
        )

        self.lbl_tr_status = ttk.Label(tr_frame, text="Ожидание")
        self.lbl_tr_status.pack(anchor="w", pady=(4, 0))

        # 3. Экспорт модели
        ex_frame = ttk.LabelFrame(parent, text="3. Экспорт модели под текущую GPU (export_model.py)", padding=10)
        ex_frame.pack(fill="x")

        ex_r1 = ttk.Frame(ex_frame)
        ex_r1.pack(fill="x", pady=(0, 6))
        ttk.Label(ex_r1, text="Файл .pt:").pack(side="left")
        self.var_ex_weights = tk.StringVar(value="models/best.pt")
        ttk.Entry(ex_r1, textvariable=self.var_ex_weights).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(ex_r1, text="...", width=4, command=self._browse_ex_weights).pack(side="left")

        ex_r2 = ttk.Frame(ex_frame)
        ex_r2.pack(fill="x")
        ttk.Label(ex_r2, text="Формат:").pack(side="left")
        self.var_ex_fmt = tk.StringVar(value="auto")
        ttk.Combobox(
            ex_r2, textvariable=self.var_ex_fmt, values=["auto", "onnx", "engine"], state="readonly", width=10
        ).pack(side="left", padx=(4, 12))
        self.btn_export = ttk.Button(ex_r2, text="Экспортировать и перезагрузить модель", command=self._start_export)
        self.btn_export.pack(side="left", fill="x", expand=True)

        self.lbl_ex_status = ttk.Label(ex_frame, text="Ожидание")
        self.lbl_ex_status.pack(anchor="w", pady=(4, 0))

    def _pick_dir(self, var: tk.StringVar):
        chosen = filedialog.askdirectory()
        if chosen:
            var.set(chosen)

    def _browse_ex_weights(self):
        chosen = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pt"), ("All files", "*.*")])
        if chosen:
            self.var_ex_weights.set(chosen)

    def _run_legacy_convert(self):
        try:
            count = run_convert_legacy_masks(self.var_leg_img.get().strip(), self.var_leg_mask.get().strip())
            messagebox.showinfo("Готово", f"Сконвертировано {count} пар в dataset/raw_session/legacy_converted.")
        except Exception as exc:
            messagebox.showerror("Ошибка конвертации", str(exc))

    def _pack_for_colab(self):
        try:
            zip_path = pack_dataset_zip("dataset", "dataset.zip")
            messagebox.showinfo("Готово", f"Архив создан:\n{zip_path}\n\nЗагрузите его на Google Диск и обучите в Colab!")
            os.startfile(str(Path(zip_path).parent))
        except Exception as exc:
            messagebox.showerror("Ошибка архивации", str(exc))

    def _start_train(self):
        if not torch.cuda.is_available():
            ok = messagebox.askyesno(
                "Нет NVIDIA CUDA",
                "На CPU обучение YOLO26s займёт несколько часов.\n"
                "Рекомендуется нажать 'Сделать dataset.zip для Colab'.\n\nВсё равно запустить локально?",
            )
            if not ok:
                return

        try:
            epochs = int(self.var_tr_epochs.get())
            batch = int(self.var_tr_batch.get())
        except Exception:
            messagebox.showwarning("Обучение", "Проверьте поля Эпохи и Batch.")
            return

        base_model = self.var_tr_model.get().strip() or "yolo26s.pt"
        data_yaml = str(Path(self.cfg.train.data_yaml).resolve())
        if not Path(data_yaml).exists():
            messagebox.showwarning("Обучение", "Файл dataset/data.yaml не найден. Сначала соберите датасет.")
            return

        self.btn_train_start.config(state="disabled")
        self.lbl_tr_status.config(text="Идёт обучение (смотрите прогресс в консоли)...")

        def worker():
            try:
                device = 0 if torch.cuda.is_available() else "cpu"
                model = YOLO(base_model)
                results = model.train(
                    data=data_yaml,
                    epochs=epochs,
                    imgsz=self.cfg.model.img_size,
                    batch=batch,
                    device=device,
                    patience=25,
                    save=True,
                    project=self.cfg.train.project,
                    name=self.cfg.train.name,
                    exist_ok=True,
                    fliplr=0.5,
                    flipud=0.0,
                    degrees=0.0,
                    mosaic=1.0,
                    mixup=0.1,
                    scale=0.5,
                    hsv_h=0.015,
                    hsv_s=0.4,
                    hsv_v=0.4,
                    close_mosaic=15,
                )
                best_pt = Path(results.save_dir) / "weights" / "best.pt"
                if best_pt.exists():
                    Path("models").mkdir(exist_ok=True)
                    shutil.copy2(best_pt, Path("models") / "best.pt")

                def done():
                    self.lbl_tr_status.config(text="Готово! Лучшие веса скопированы в models/best.pt")
                    self.btn_train_start.config(state="normal")
                    self.controller.reload_detector()

                self.root.after(0, done)
            except Exception as exc:
                self.root.after(
                    0,
                    lambda: (
                        messagebox.showerror("Ошибка обучения", str(exc)),
                        self.lbl_tr_status.config(text="Ошибка обучения"),
                        self.btn_train_start.config(state="normal"),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _start_export(self):
        weights = self.var_ex_weights.get().strip()
        fmt = self.var_ex_fmt.get()
        if not Path(weights).exists():
            messagebox.showwarning("Экспорт", f"Файл не найден: {weights}")
            return

        self.btn_export.config(state="disabled")
        self.lbl_ex_status.config(text="Выполняется экспорт...")

        def worker():
            try:
                has_cuda = torch.cuda.is_available()
                if fmt == "auto":
                    if has_cuda:
                        try:
                            import tensorrt  # noqa: F401
                            target_fmt = "engine"
                        except ImportError:
                            target_fmt = "onnx"
                    else:
                        target_fmt = "onnx"
                else:
                    target_fmt = fmt

                if target_fmt == "engine" and not has_cuda:
                    raise RuntimeError("TensorRT (.engine) доступен только на видеокартах NVIDIA.")

                device = 0 if has_cuda else "cpu"
                use_half = (target_fmt == "engine") and has_cuda
                exported = Path(
                    YOLO(weights).export(
                        format=target_fmt,
                        imgsz=self.cfg.model.img_size,
                        half=use_half,
                        simplify=True,
                        device=device,
                    )
                )
                target = Path("models") / exported.name
                target.parent.mkdir(exist_ok=True)
                if exported.resolve() != target.resolve():
                    shutil.move(str(exported), str(target))

                def done():
                    self.lbl_ex_status.config(text=f"Готово: {target}")
                    self.btn_export.config(state="normal")
                    self.controller.reload_detector()

                self.root.after(0, done)
            except Exception as exc:
                self.root.after(
                    0,
                    lambda: (
                        messagebox.showerror("Ошибка экспорта", str(exc)),
                        self.lbl_ex_status.config(text="Ошибка экспорта"),
                        self.btn_export.config(state="normal"),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Обновление UI ----------------
    def _poll_status(self):
        st = self.controller.get_status()

        # Показ/скрытие главного окна по горячей клавише (F7)
        if st.panel_visible != self._last_panel_visible:
            self._last_panel_visible = st.panel_visible
            if st.panel_visible:
                self.root.deiconify()
                self.root.lift()
            else:
                self.root.withdraw()

        self.lbl_ui_status.config(
            text=f"AutoShot: {'ВКЛ' if st.auto_check else 'ВЫКЛ'} | Кроп: {st.crop_size}x{st.crop_size}"
        )
        self.lbl_ui_model.config(text=f"Модель: {st.model_info} | Задержка: {st.latency_ms:.1f} мс")

        self.btn_auto.config(text=f"AutoShot: {'ON' if st.auto_check else 'OFF'}")
        self.btn_target.config(text=f"Цель: {'CT' if st.enemy_class == 0 else 'T'}")
        self.btn_boxes.config(text=f"Рамки ИИ: {'ON' if st.show_boxes else 'OFF'}")
        self.btn_debug.config(text=f"Окно кропа: {'ON' if st.show_predictions else 'OFF'}")
        self.btn_hud.config(text=f"HUD: {'ON' if st.hud_visible else 'OFF'}")

        folder_name = RECORD_MODES.get(st.record_mode, st.record_mode)
        self.btn_rec.config(text="Стоп автозаписи" if st.recording else "Автозапись (F8)")
        self.btn_rec_mode.config(text=f"Папка: {folder_name}")
        self.lbl_rec_info.config(text=f"Записано за сессию: {st.recorded_count} кадров")

        self.hud.sync(st, self.cfg.hotkeys)
        self.box_overlay.sync(st.show_boxes, st.detections, st.enemy_class, st.model_loaded)

        # Синхронизация звукового радара
        if st.radar_visible != self._last_radar_enabled:
            self._last_radar_enabled = st.radar_visible
            self.cfg.sound_radar.enabled = st.radar_visible
            if st.radar_visible:
                self.radar_engine.start()
            else:
                self.radar_engine.stop()

        self.btn_radar_toggle.config(text=f"Звуковой радар: {'ВКЛ' if st.radar_visible else 'ВЫКЛ'}")
        self.lbl_radar_dev.config(text=f"Устройство: {self.radar_engine.device_info_text}")

        self.lbl_radar_channels.config(text=f"Каналы: {self.radar_engine.channel_debug_text or '-'}")

        if st.radar_visible:
            levels, active_shape = self.radar_engine.get_state()
        else:
            levels, active_shape = [], "circle"
        self.radar_overlay.sync(st.radar_visible, levels, active_shape)

        self.root.after(25, self._poll_status)

    def _on_close(self):
        self.controller.stop()
        self.radar_engine.stop()
        self.cfg.sound_radar.enabled = self.controller.radar_visible
        self.cfg.ui.hud_visible = self.controller.hud_visible
        save_config(self.cfg, self.config_path)
        self.root.destroy()

    def run(self):
        self.controller.start()
        self.root.after(25, self._poll_status)
        self.root.mainloop()