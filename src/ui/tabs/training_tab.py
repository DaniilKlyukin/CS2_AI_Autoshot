import threading
from pathlib import Path
from typing import Callable
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

from src.application.training_service import TrainingService


class TrainingTab:
    def __init__(self, parent, cfg, train_service: TrainingService, shell, on_model_ready: Callable[[], None]):
        self.cfg = cfg
        self.train_service = train_service
        self.shell = shell
        self.on_model_ready = on_model_ready

        dev_text = self.train_service.cuda_device_text
        dev_color = "#008000" if self.train_service.cuda_available else "#b26a00"

        tr_frame = ttk.LabelFrame(parent, text="1. Обучение модели / Архив для Google Colab", padding=10)
        tr_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(tr_frame, text=f"Устройство обучения: {dev_text}", foreground=dev_color).pack(
            anchor="w", pady=(0, 6)
        )

        g = ttk.Frame(tr_frame)
        g.pack(fill="x", pady=(0, 6))

        ttk.Label(g, text="Базовая модель:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.var_tr_model = tk.StringVar(value=cfg.train.base_model)
        ttk.Combobox(g, textvariable=self.var_tr_model, values=["yolo26s.pt", "yolo26n.pt", "yolo11s.pt"], width=14).grid(row=0, column=1, sticky="w", pady=2)

        ttk.Label(g, text="Эпохи:").grid(row=0, column=2, sticky="w", padx=(18, 6), pady=2)
        self.var_tr_epochs = tk.StringVar(value=str(cfg.train.epochs))
        ttk.Entry(g, textvariable=self.var_tr_epochs, width=8).grid(row=0, column=3, sticky="w", pady=2)

        ttk.Label(g, text="Batch:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        self.var_tr_batch = tk.StringVar(value=str(cfg.train.batch))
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

        ex_frame = ttk.LabelFrame(parent, text="2. Экспорт модели под текущую GPU", padding=10)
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
        ttk.Combobox(ex_r2, textvariable=self.var_ex_fmt, values=["auto", "onnx", "engine"], state="readonly", width=10).pack(side="left", padx=(4, 12))
        self.btn_export = ttk.Button(ex_r2, text="Экспортировать и перезагрузить модель", command=self._start_export)
        self.btn_export.pack(side="left", fill="x", expand=True)

        self.lbl_ex_status = ttk.Label(ex_frame, text="Ожидание")
        self.lbl_ex_status.pack(anchor="w", pady=(4, 0))

    def _start_train(self):
        if not self.train_service.cuda_available:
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
                target = self.train_service.train(epochs=epochs, batch=batch, base_model=base_model, data_yaml=data_yaml)
                self.on_model_ready()
                self.lbl_tr_status.after(0, lambda: (
                    self.lbl_tr_status.config(text="Готово! Лучшие веса скопированы в models/best.pt" if target else "Обучение завершено, веса не найдены"),
                    self.btn_train_start.config(state="normal"),
                ))
            except Exception as exc:
                err = str(exc)
                self.lbl_tr_status.after(0, lambda err=err: (
                    messagebox.showerror("Ошибка обучения", err),
                    self.lbl_tr_status.config(text="Ошибка обучения"),
                    self.btn_train_start.config(state="normal"),
                ))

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
                target = self.train_service.export(weights=weights, fmt=fmt)
                self.on_model_ready()
                self.lbl_ex_status.after(0, lambda: (
                    self.lbl_ex_status.config(text=f"Готово: {target}"),
                    self.btn_export.config(state="normal"),
                ))
            except Exception as exc:
                err = str(exc)
                self.lbl_ex_status.after(0, lambda err=err: (
                    messagebox.showerror("Ошибка экспорта", err),
                    self.lbl_ex_status.config(text="Ошибка экспорта"),
                    self.btn_export.config(state="normal"),
                ))

        threading.Thread(target=worker, daemon=True).start()

    def _browse_ex_weights(self):
        chosen = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pt"), ("All files", "*.*")])
        if chosen:
            self.var_ex_weights.set(chosen)

    def _pack_for_colab(self):
        from src.application.dataset_service import pack_dataset_zip
        try:
            zip_path = pack_dataset_zip("dataset", "dataset.zip")
            messagebox.showinfo("Готово", f"Архив создан:\n{zip_path}\n\nЗагрузите его на Google Диск и обучите в Colab!")
            self.shell.open_folder(str(Path(zip_path).parent))
        except Exception as exc:
            messagebox.showerror("Ошибка архивации", str(exc))
