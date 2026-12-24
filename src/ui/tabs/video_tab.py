import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

from src.application.video_service import run_extract_from_video


class VideoTab:
    def __init__(self, parent, cfg, on_save_config):
        self.cfg = cfg
        self.on_save_config = on_save_config
        self._video_stop_event = threading.Event()

        src_frame = ttk.LabelFrame(parent, text="Источник видео (ссылка YouTube или локальный файл)", padding=10)
        src_frame.pack(fill="x", pady=(0, 8))

        r_src = ttk.Frame(src_frame)
        r_src.pack(fill="x", pady=(0, 6))
        ttk.Label(r_src, text="URL / файл:", width=11).pack(side="left")
        self.var_vid_src = tk.StringVar(value="")
        self.ent_vid_src = ttk.Entry(r_src, textvariable=self.var_vid_src)
        self.ent_vid_src.pack(side="left", fill="x", expand=True, padx=4)
        self.ent_vid_src.bind("<<Paste>>", self._paste_url)
        ttk.Button(r_src, text="Выбрать файл...", command=self._browse_video_file).pack(side="left")

        r_out = ttk.Frame(src_frame)
        r_out.pack(fill="x")
        ttk.Label(r_out, text="Сохранять в:", width=11).pack(side="left")
        self.var_vid_out = tk.StringVar(value="dataset/raw_session/mixed/images")
        ttk.Entry(r_out, textvariable=self.var_vid_out).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(r_out, text="...", width=4, command=self._browse_video_out).pack(side="left")
        ttk.Button(r_out, text="Открыть", command=self._open_video_out).pack(side="left")

        r_px = ttk.Frame(src_frame)
        r_px.pack(fill="x", pady=(4, 0))
        ttk.Label(r_px, text="Прокси:", width=11).pack(side="left")
        self.var_vid_proxy = tk.StringVar(value="")
        ttk.Entry(r_px, textvariable=self.var_vid_proxy, width=28).pack(side="left", padx=4)
        ttk.Label(r_px, text="(пусто=авто, 'none'=без системного, или socks5://127.0.0.1:10808)", foreground="#666666").pack(side="left")

        opt_frame = ttk.LabelFrame(parent, text="Параметры нарезки кадров", padding=10)
        opt_frame.pack(fill="x", pady=(0, 8))

        grid = ttk.Frame(opt_frame)
        grid.pack(fill="x", pady=(0, 6))

        self.var_vid_interval = tk.StringVar(value="1.0")
        self.var_vid_start = tk.StringVar(value="0")
        self.var_vid_end = tk.StringVar(value="0")
        self.var_vid_max = tk.StringVar(value="5000")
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
        self.var_vid_autolabel = tk.BooleanVar(value=True)
        self.var_vid_keep = tk.BooleanVar(value=False)
        self.var_vid_ffmpeg = tk.BooleanVar(value=True)
        self.var_vid_keyframes = tk.BooleanVar(value=False)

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
        ttk.Checkbutton(
            opt_frame,
            text="Использовать FFmpeg (быстрее; если нет — автопереход на OpenCV×4)",
            variable=self.var_vid_ffmpeg,
        ).pack(anchor="w", pady=1)
        ttk.Checkbutton(
            opt_frame,
            text="Только ключевые кадры / I-frames (ультрабыстро, игнорирует интервал)",
            variable=self.var_vid_keyframes,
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

    def _paste_url(self, event=None):
        try:
            self.ent_vid_src.clipboard_get()
        except tk.TclError:
            return "break"
        try:
            text = self.ent_vid_src.clipboard_get()
        except tk.TclError:
            text = ""
        if text:
            self.var_vid_src.set(text.strip())
        return "break"

    def _browse_video_out(self):
        chosen = filedialog.askdirectory(initialdir=str(Path("dataset").resolve()))
        if chosen:
            self.var_vid_out.set(chosen)

    def _open_video_out(self):
        path = Path(self.var_vid_out.get().strip() or "dataset/raw_session/mixed").resolve()
        path.mkdir(parents=True, exist_ok=True)
        import os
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
                    self.lbl_vid_status.after(0, lambda pct=pct, msg=msg: (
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
                    proxy=self.var_vid_proxy.get().strip(),
                    use_ffmpeg=bool(self.var_vid_ffmpeg.get()),
                    keyframes_only=bool(self.var_vid_keyframes.get()),
                    stop_event=self._video_stop_event,
                    on_progress=on_prog,
                )
                prefix = "Остановлено!" if stopped else "Готово!"
                msg = f"{prefix} Сохранено: {saved} (дубли: {dup}, пустых: {empty})"
                self.lbl_vid_status.after(0, lambda: (
                    self.lbl_vid_status.configure(text=msg),
                    self.btn_vid_start.configure(state="normal"),
                    self.btn_vid_stop.configure(state="disabled"),
                    self.progress_vid.configure(value=100 if not stopped else self.progress_vid["value"]),
                ))
            except Exception as exc:
                err = str(exc)
                self.lbl_vid_status.after(0, lambda err=err: (
                    messagebox.showerror("Ошибка обработки видео", err),
                    self.lbl_vid_status.configure(text="Ошибка"),
                    self.btn_vid_start.configure(state="normal"),
                    self.btn_vid_stop.configure(state="disabled"),
                ))

        threading.Thread(target=worker, daemon=True).start()
