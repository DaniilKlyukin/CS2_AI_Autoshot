import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

from src.ui import AutoshotAppUI


def main():
    app = AutoshotAppUI("config.yaml")
    app.run()


if __name__ == "__main__":
    main()