import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

from src.application.dataset_service import run_autolabel, run_prepare_dataset
from src.domain.models import RECORD_MODES
from src.ui.widgets import LabeledSlider


class DatasetTab:
    def __init__(self, parent, cfg, autoshot, shell, on_save_config):
        self.cfg = cfg
        self.autoshot = autoshot
        self.shell = shell
        self.on_save_config = on_save_config

        rec_frame = ttk.LabelFrame(parent, text="1. Сбор кадров (1 нажатие F1 = 1 снимок в выбранную папку)", padding=10)
        rec_frame.pack(fill="x", pady=(0, 8))

        r_row1 = ttk.Frame(rec_frame)
        r_row1.pack(fill="x", pady=(0, 6))
        ttk.Button(r_row1, text="Снимок сейчас", command=self.autoshot.take_manual_screenshot).pack(side="left", padx=(0, 6))
        self.btn_rec = ttk.Button(r_row1, text="Автозапись (F8)", command=self.autoshot.toggle_recording)
        self.btn_rec.pack(side="left", padx=(0, 6))
        self.btn_rec_mode = ttk.Button(r_row1, text="Папка: ct_only", command=self.autoshot.switch_record_mode)
        self.btn_rec_mode.pack(side="left", padx=(0, 6))
        ttk.Button(r_row1, text="Открыть raw_session", command=self._open_raw_session).pack(side="left")

        r_row2 = ttk.Frame(rec_frame)
        r_row2.pack(fill="x", pady=(0, 4))
        ttk.Label(r_row2, text="Формат:").pack(side="left")
        self.var_img_fmt = tk.StringVar(value=cfg.recorder.image_format)
        cb_fmt = ttk.Combobox(r_row2, textvariable=self.var_img_fmt, values=["jpg", "webp", "png"], state="readonly", width=7)
        cb_fmt.pack(side="left", padx=(4, 12))
        cb_fmt.bind("<<ComboboxSelected>>", lambda _e: self._apply_rec_cfg())

        ttk.Label(r_row2, text="Качество (jpg/webp):").pack(side="left")
        self.var_img_q = tk.IntVar(value=cfg.recorder.image_quality)
        sp_q = ttk.Spinbox(r_row2, textvariable=self.var_img_q, from_=70, to=98, width=5, command=self._apply_rec_cfg)
        sp_q.pack(side="left", padx=4)
        sp_q.bind("<FocusOut>", lambda _e: self._apply_rec_cfg())

        self.var_smart_rec = tk.BooleanVar(value=cfg.recorder.smart_only_detected)
        ttk.Checkbutton(
            rec_frame,
            text="Умный сбор (F8): сохранять с .txt только когда ИИ видит >= 1 игрока",
            variable=self.var_smart_rec,
            command=self._apply_rec_cfg,
        ).pack(anchor="w", pady=(2, 2))

        self.lbl_rec_info = ttk.Label(rec_frame, text="Сохранено за сессию: 0 кадров")
        self.lbl_rec_info.pack(anchor="w", pady=(2, 0))

        auto_frame = ttk.LabelFrame(parent, text="2. Авторазметка кадров (Pseudo-Labeling)", padding=10)
        auto_frame.pack(fill="x", pady=(0, 8))

        a_row1 = ttk.Frame(auto_frame)
        a_row1.pack(fill="x", pady=2)
        ttk.Label(a_row1, text="Папка:", width=8).pack(side="left")
        self.var_al_dir = tk.StringVar(value="dataset/raw_session/ct_only/images")
        ttk.Entry(a_row1, textvariable=self.var_al_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(a_row1, text="...", width=4, command=self._browse_al_dir).pack(side="left")

        a_row2 = ttk.Frame(auto_frame)
        a_row2.pack(fill="x", pady=4)
        ttk.Label(a_row2, text="Режим:", width=8).pack(side="left")
        self.var_al_mode = tk.StringVar(value="coco_ct")
        ttk.Combobox(a_row2, textvariable=self.var_al_mode, values=["coco_ct", "coco_t", "custom"], state="readonly", width=12).pack(side="left", padx=(4, 12))

        ttk.Label(a_row2, text="conf:").pack(side="left")
        self.var_al_conf = tk.DoubleVar(value=0.28)
        ttk.Entry(a_row2, textvariable=self.var_al_conf, width=6).pack(side="left", padx=4)

        self.btn_run_al = ttk.Button(a_row2, text="Запустить авторазметку", command=self._start_autolabel)
        self.btn_run_al.pack(side="right")

        self.progress_al = ttk.Progressbar(auto_frame, mode="determinate")
        self.progress_al.pack(fill="x", pady=(4, 2))
        self.lbl_al_status = ttk.Label(auto_frame, text="Ожидание")
        self.lbl_al_status.pack(anchor="w")

        build_frame = ttk.LabelFrame(parent, text="3. Проверка в X-AnyLabeling и сборка датасета", padding=10)
        build_frame.pack(fill="x")

        x_row = ttk.Frame(build_frame)
        x_row.pack(fill="x", pady=(0, 6))
        ttk.Label(x_row, text="X-AnyLabeling.exe:").pack(side="left")
        self.var_xany = tk.StringVar(value=cfg.ui.x_anylabeling_path)
        ttk.Entry(x_row, textvariable=self.var_xany).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(x_row, text="...", width=4, command=self._browse_xany).pack(side="left")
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

    def _apply_rec_cfg(self):
        self.cfg.recorder.image_format = self.var_img_fmt.get()
        try:
            q = int(self.var_img_q.get())
            self.cfg.recorder.image_quality = max(70, min(98, q))
        except Exception:
            pass
        self.cfg.recorder.smart_only_detected = bool(self.var_smart_rec.get())

    def _open_raw_session(self):
        path = Path(self.cfg.recorder.output_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        self.shell.open_folder(str(path))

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
        self.shell.launch(exe)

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
                    parent = self.lbl_al_status.master
                    parent.after(0, lambda pct=pct, msg=msg: (
                        self.progress_al.configure(value=pct),
                        self.lbl_al_status.configure(text=msg),
                    ))

                total, non_empty = run_autolabel(
                    images_dir=img_dir, mode=mode, conf=conf,
                    imgsz=self.cfg.model.img_size, on_progress=on_prog,
                )
                self.lbl_al_status.after(0, lambda: (
                    self.lbl_al_status.configure(text=f"Готово! Всего: {total}, с игроками: {non_empty}"),
                    self.btn_run_al.configure(state="normal"),
                ))
            except Exception as exc:
                err = str(exc)
                self.lbl_al_status.after(0, lambda err=err: (
                    messagebox.showerror("Ошибка авторазметки", err),
                    self.lbl_al_status.configure(text="Ошибка"),
                    self.btn_run_al.configure(state="normal"),
                ))

        threading.Thread(target=worker, daemon=True).start()

    def _run_prepare_dataset(self):
        base = Path(self.cfg.recorder.output_dir)
        # Берём ВСЕ подпапки внутри raw_session независимо от их имён
        sources = [str(p) for p in sorted(base.iterdir()) if p.is_dir()]
        try:
            train_n, val_n, labeled_n, yaml_path = run_prepare_dataset(
                sources,
                out_dataset_dir="dataset",
                clear_existing=bool(self.var_clear_ds.get()),
            )
            empty_n = (train_n + val_n) - labeled_n
            messagebox.showinfo(
                "Датасет собран",
                f"Успешно!\ntrain: {train_n} | val: {val_n}\n"
                f"С рамками: {labeled_n} | пустых: {empty_n}\nКонфиг: {yaml_path}",
            )
        except Exception as exc:
            messagebox.showerror("Ошибка сборки", str(exc))

    def sync_record_info(self, count: int):
        self.lbl_rec_info.config(text=f"Записано за сессию: {count} кадров")
        folder_name = RECORD_MODES.get(self.autoshot.record_mode, self.autoshot.record_mode)
        self.btn_rec_mode.config(text=f"Папка: {folder_name}")
