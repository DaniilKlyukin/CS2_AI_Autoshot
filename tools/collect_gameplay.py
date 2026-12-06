import datetime
import sys
import time
from pathlib import Path

import keyboard

# Чтобы импорты src.* работали при запуске из любой папки
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.capture import ScreenCapture
from src.config import load_config


def main():
    cfg = load_config(str(ROOT_DIR / "config.yaml"))
    capture = ScreenCapture(
        fov_crop_ratio=cfg.capture.fov_crop_ratio,
        fixed_crop_size=cfg.capture.fixed_crop_size,
        use_dxcam=cfg.capture.use_dxcam,
    )

    base_out = ROOT_DIR / "dataset" / "raw_session"
    folders = {
        "ct": base_out / "ct_only",
        "t": base_out / "t_only",
        "mixed": base_out / "mixed",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    current_mode = "ct"
    recording = False
    interval_sec = 0.5  # Сохранять 2 кадра в секунду

    print("=== Сборщик датасета запущен ===")
    print("F8 — Вкл/Выкл автосбор кадров")
    print("F9 — Сменить папку записи (ct_only -> t_only -> mixed)")
    print("F10 — Выход")

    last_save = 0.0
    last_key = 0.0
    count = 0

    while True:
        now = time.perf_counter()

        if keyboard.is_pressed("F10"):
            print(f"Выход. Всего сохранено: {count}")
            break

        if (now - last_key) > 0.4:
            if keyboard.is_pressed("F8"):
                last_key = now
                recording = not recording
                print(f"[Запись] {'ВКЛ' if recording else 'ПАУЗА'} (режим: {current_mode})")

            elif keyboard.is_pressed("F9"):
                last_key = now
                modes = ["ct", "t", "mixed"]
                current_mode = modes[(modes.index(current_mode) + 1) % len(modes)]
                print(f"[Режим папки] Текущая папка: {folders[current_mode].name}")

        if recording and (now - last_save) >= interval_sec:
            last_save = now
            img = capture.grab_pil_rgb()
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            out_path = folders[current_mode] / f"{current_mode}_{ts}.png"
            img.save(out_path)
            count += 1
            if count % 20 == 0:
                print(f"Собрано кадров: {count}")

        time.sleep(0.01)


if __name__ == "__main__":
    main()