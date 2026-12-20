import tkinter as tk
from tkinter import ttk


class LabeledSlider:
    """Ползунок с подписью и значением справа (целые / 0.01 / 0.001)."""

    def __init__(self, parent, label_text, var, from_, to, res, callback, label_width=30, value_width=7):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)

        ttk.Label(row, text=label_text, width=label_width).pack(side="left")

        def fmt(v):
            if res >= 1:
                return f"{int(round(float(v)))}"
            if res < 0.01:
                return f"{float(v):.3f}"
            return f"{float(v):.2f}"

        val_lbl = ttk.Label(row, text=fmt(var.get()), width=value_width)
        val_lbl.pack(side="right")

        def on_change(_v):
            val_lbl.config(text=fmt(var.get()))
            callback()

        tk.Scale(
            row,
            variable=var,
            from_=from_,
            to=to,
            resolution=res,
            orient="horizontal",
            showvalue=False,
            command=on_change,
        ).pack(side="left", fill="x", expand=True, padx=6)

        self.row = row
        self.var = var
